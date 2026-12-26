import argparse
from contextlib import contextmanager
import datetime as dt
import hashlib
import hmac
import json
import os
import secrets
import sqlite3
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse, parse_qs
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parent
DATA = Path(os.environ.get("TASK_DATA", ROOT / "data"))
TZ = ZoneInfo(os.environ.get("TASK_TZ", "Asia/Kolkata"))
LOCK = threading.RLock()

def now():
    return dt.datetime.now(TZ)

@contextmanager
def connect():
    DATA.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(DATA / "tasks.db", timeout=15)
    try:
        c.row_factory = sqlite3.Row
        with c:
            yield c
    finally:
        c.close()

def init():
    with connect() as c:
        c.execute("PRAGMA journal_mode=WAL")
        c.executescript("""
        CREATE TABLE IF NOT EXISTS tasks (
          id TEXT PRIMARY KEY, title TEXT NOT NULL, due TEXT, status TEXT NOT NULL,
          priority TEXT NOT NULL, source TEXT, created TEXT NOT NULL, updated TEXT NOT NULL,
          revision INTEGER NOT NULL DEFAULT 1, deleted INTEGER NOT NULL DEFAULT 0);
        CREATE INDEX IF NOT EXISTS task_voice_dedup ON tasks(created, title);
        CREATE TABLE IF NOT EXISTS voice_reviews (
          id TEXT PRIMARY KEY, title TEXT NOT NULL, due TEXT, priority TEXT NOT NULL,
          source TEXT NOT NULL, reason TEXT NOT NULL, created TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS voice_preferences (
          key TEXT PRIMARY KEY, value TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS speech_corrections (
          heard_key TEXT PRIMARY KEY, heard TEXT NOT NULL, intended TEXT NOT NULL,
          updated TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS notifications (
          id INTEGER PRIMARY KEY AUTOINCREMENT, task_id TEXT, revision INTEGER, at TEXT, title TEXT,
          UNIQUE(task_id,revision,at));
        CREATE TABLE IF NOT EXISTS reminders (
          task_id TEXT NOT NULL, revision INTEGER NOT NULL, at TEXT NOT NULL,
          delivered INTEGER NOT NULL DEFAULT 0, PRIMARY KEY(task_id,revision,at));
        """)
    token_file = DATA / "token"
    if not token_file.exists():
        fd = os.open(token_file, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        with os.fdopen(fd, "w") as f:
            f.write(secrets.token_urlsafe(32))
    return token_file.read_text().strip()

def reminder_times(due, priority, created):
    if not due:
        return []
    end = dt.datetime.fromisoformat(due).astimezone(TZ)
    start = dt.datetime.fromisoformat(created)
    offsets = [dt.timedelta(minutes=15)]
    if end - start > dt.timedelta(hours=4):
        offsets.insert(0, dt.timedelta(hours=2))
    if priority == "high" and end - start > dt.timedelta(days=1):
        offsets.insert(0, dt.timedelta(days=1))
    return [x.isoformat() for off in offsets if (x := end - off) > start] or ([start.isoformat()] if end > start else [])

def schedule(c, task):
    if task["status"] != "open" or task["deleted"]:
        return
    for at in reminder_times(task["due"], task["priority"], task["updated"]):
        c.execute("INSERT OR IGNORE INTO reminders(task_id,revision,at) VALUES(?,?,?)",
                  (task["id"], task["revision"], at))

def validate_due(value):
    if not value:
        return None
    x = dt.datetime.fromisoformat(value)
    return (x.replace(tzinfo=TZ) if x.tzinfo is None else x.astimezone(TZ)).isoformat()

def create_task(title, due=None, priority="normal", source=None, deduplicate=False, review_id=None):
    title = str(title).strip()[:300]
    if not title or priority not in ("normal", "high", "low"):
        raise ValueError("Invalid task")
    stamp = now().isoformat()
    task = dict(id=str(uuid.uuid4()), title=title, due=validate_due(due), status="open",
                priority=priority, source=str(source or "")[:4000], created=stamp, updated=stamp,
                revision=1, deleted=0)
    with LOCK, connect() as c:
        if review_id is not None:
            review=c.execute("SELECT source FROM voice_reviews WHERE id=?",(review_id,)).fetchone()
            if not review:raise ValueError("Review already handled or not found")
            task["source"]=review["source"]
        if deduplicate:
            recent = (now()-dt.timedelta(minutes=2)).isoformat()
            row = c.execute("""SELECT * FROM tasks WHERE deleted=0 AND status='open'
                               AND created>=? AND lower(title)=lower(?) AND due IS ?""",
                            (recent,task["title"],task["due"])).fetchone()
            if row:
                return {**dict(row),"duplicate":True}
        c.execute("INSERT INTO tasks VALUES(:id,:title,:due,:status,:priority,:source,:created,:updated,:revision,:deleted)", task)
        schedule(c, task)
        if review_id is not None:c.execute("DELETE FROM voice_reviews WHERE id=?",(review_id,))
    return task

def stage_voice_review(task,source,reason):
    item=dict(id=str(uuid.uuid4()),title=str(task.get("title") or source)[:300],
              due=validate_due(task.get("due")),priority=task.get("priority","normal"),
              source=str(source)[:4000],reason=str(reason)[:250],created=now().isoformat())
    with LOCK,connect() as c:
        if c.execute("SELECT COUNT(*) FROM voice_reviews").fetchone()[0]>=100:
            raise RuntimeError("Review inbox is full; resolve pending items")
        c.execute("INSERT INTO voice_reviews VALUES(:id,:title,:due,:priority,:source,:reason,:created)",item)
    return item

def discard_voice_review(id):
    with LOCK,connect() as c:
        c.execute("DELETE FROM voice_reviews WHERE id=?",(id,))
    return {"discarded":True}

def update_task(id, changes):
    with LOCK, connect() as c:
        row = c.execute("SELECT * FROM tasks WHERE id=? AND deleted=0", (id,)).fetchone()
        if not row:
            raise KeyError("Task not found")
        task = dict(row)
        if changes.get("revision") != task["revision"]:
            raise RuntimeError("Task changed on another device. Refresh and retry.")
        if "title" in changes:
            task["title"] = str(changes["title"]).strip()[:300]
            if not task["title"]:
                raise ValueError("Empty title")
        if "due" in changes:
            task["due"] = validate_due(changes["due"])
        for key, allowed in (("status", ("open", "done")), ("priority", ("normal", "high", "low"))):
            if key in changes:
                if changes[key] not in allowed:
                    raise ValueError("Invalid " + key)
                task[key] = changes[key]
        task["deleted"] = int(bool(changes.get("deleted", False)))
        task["updated"] = now().isoformat()
        task["revision"] += 1
        c.execute("""UPDATE tasks SET title=:title,due=:due,status=:status,priority=:priority,
                  updated=:updated,revision=:revision,deleted=:deleted WHERE id=:id""", task)
        schedule(c, task)
        return task

PAUSE_OPTIONS=(2.5,4.0,6.0)
def get_pause_seconds():
    with connect() as c:
        row=c.execute("SELECT value FROM voice_preferences WHERE key='pause_seconds'").fetchone()
    return float(row[0]) if row and float(row[0]) in PAUSE_OPTIONS else 2.5

def set_pause_seconds(seconds):
    if isinstance(seconds,bool) or seconds not in PAUSE_OPTIONS:raise ValueError("Select 2.5, 4, or 6 seconds")
    with LOCK,connect() as c:
        c.execute("INSERT OR REPLACE INTO voice_preferences(key,value) VALUES('pause_seconds',?)",(str(seconds),))
    return float(seconds)

def speech_corrections():
    with connect() as c:
        return [dict(r) for r in c.execute(
            "SELECT heard,intended,updated FROM speech_corrections ORDER BY updated DESC LIMIT 200")]

def learn_speech(heard,intended):
    from speech_learning import phrase, MAX_RULES
    heard,intended=phrase(heard),phrase(intended)
    key=heard.casefold()
    if key==intended.casefold():
        raise ValueError("The correction must differ from what EDITH heard")
    with LOCK,connect() as c:
        exists=c.execute("SELECT 1 FROM speech_corrections WHERE heard_key=?",(key,)).fetchone()
        if not exists and c.execute("SELECT COUNT(*) FROM speech_corrections").fetchone()[0]>=MAX_RULES:
            raise ValueError("Correction limit reached; remove an unused phrase first")
        c.execute("""INSERT INTO speech_corrections(heard_key,heard,intended,updated)
                     VALUES(?,?,?,?) ON CONFLICT(heard_key) DO UPDATE SET
                     heard=excluded.heard,intended=excluded.intended,updated=excluded.updated""",
                  (key,heard,intended,now().isoformat()))
    return speech_corrections()

def forget_speech(heard):
    from speech_learning import phrase
    key=phrase(heard).casefold()
    with LOCK,connect() as c:
        c.execute("DELETE FROM speech_corrections WHERE heard_key=?",(key,))
    return speech_corrections()

def correct_speech(text):
    from speech_learning import apply_rules
    return apply_rules(text,speech_corrections())

def due_events():
    stamp = now().isoformat()
    with LOCK, connect() as c:
        rows = c.execute("""SELECT r.task_id,r.revision,r.at,t.title FROM reminders r
          JOIN tasks t ON t.id=r.task_id AND t.revision=r.revision
          WHERE r.delivered=0 AND t.status='open' AND t.deleted=0 AND r.at<=?""", (stamp,)).fetchall()
        for row in rows:
            c.execute("INSERT OR IGNORE INTO notifications(task_id,revision,at,title) VALUES(?,?,?,?)", tuple(row))
            c.execute("UPDATE reminders SET delivered=1 WHERE task_id=? AND revision=? AND at=?",
                      (row["task_id"], row["revision"], row["at"]))
        return [dict(r) for r in rows]

import re
WEEK = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
NUM = {"one":1,"two":2,"three":3,"four":4,"five":5,"six":6,"seven":7,
       "ek":1,"do":2,"teen":3,"char":4,"paanch":5,"kal":1,"aaj":0}
MONTHS = {m.lower():i for i,m in enumerate(["January","February","March","April","May","June","July","August","September","October","November","December"],1)}

HINDI = {
    "मुझे":"mujhe", "मैं":"main", "आज":"aaj", "कल":"kal", "परसों":"parso",
    "तीन":"teen", "दो":"do", "एक":"ek", "चार":"char", "पांच":"paanch", "पाँच":"paanch",
    "दिन":"din", "घंटे":"ghante", "हफ्ते":"hafte", "करना":"karna", "करनी":"karni",
    "जमा":"jama", "भेजना":"bhej", "देना":"dena", "लेना":"lena",
    "सबमिट":"submit", "कॉल":"call", "पे":"pay", "अप्लाई":"apply",
}
def normalize_language(text):
    for word, replacement in HINDI.items():
        text = text.replace(word, replacement)
    return text

def parse_deadline(text, reference=None):
    ref = reference or now()
    s = normalize_language(text).lower()
    date = None
    m = re.search(r'\b(\d{4}-\d{2}-\d{2})\b', s)
    if m:
        try: date = dt.date.fromisoformat(m[1])
        except ValueError: pass
    if date is None:
        m = re.search(r'\b(\d+|one|two|three|four|five|six|seven|ek|do|teen|char|paanch)\s*(days?|din|hours?|ghante|haft[eé]|weeks?|minutes?|mins?)\b', s)
        if m:
            n = int(m[1]) if m[1].isdigit() else NUM[m[1]]
            if n <= 365:
                if m[2].startswith(("minute","min")):
                    return (ref + dt.timedelta(minutes=n)).isoformat()
                if m[2].startswith(("hour","ghante")):
                    return (ref + dt.timedelta(hours=n)).isoformat()
                date = ref.date() + dt.timedelta(days=n * (7 if m[2].startswith(("week","haft")) else 1))
    if date is None:
        m = re.search(r'\b(\d{1,2})\s+(' + '|'.join(MONTHS) + r')(?:\s+(\d{4}))?\b', s)
        if m:
            try:
                date = dt.date(int(m[3] or ref.year), MONTHS[m[2]], int(m[1]))
                if not m[3] and date < ref.date():
                    date = date.replace(year=date.year+1)
            except ValueError: pass
    if date is None:
        for i, day in enumerate(WEEK):
            if re.search(r'\b'+day+r'\b', s):
                delta = (i-ref.weekday())%7
                if re.search(r"\bnext\s+" + day + r"\b",s) and delta==0:
                    delta=7
                date = ref.date() + dt.timedelta(days=delta)
                break
    if date is None:
        if re.search(r'\b(day after tomorrow|parso[n]?|parson)\b', s): date = ref.date()+dt.timedelta(days=2)
        elif re.search(r'\b(tomorrow|kal)\b', s): date = ref.date()+dt.timedelta(days=1)
        elif re.search(r'\b(today|aaj|tonight)\b', s): date = ref.date()
    # Speech-to-text often emits words and spaced letters ("six p m").
    clock_words = {"one":1,"two":2,"three":3,"four":4,"five":5,"six":6,"seven":7,
                   "eight":8,"nine":9,"ten":10,"eleven":11,"twelve":12}
    explicit_clock = False
    hour, minute = (21,0) if "tonight" in s else (23,59)
    m = re.search(r"\b(\d{1,2}|"+ "|".join(clock_words) +r")(?::(\d{2}))?\s*([ap])\s*\.?\s*m\.?(?!\w)",s)
    if m:
        h = int(m[1]) if m[1].isdigit() else clock_words[m[1]]
        candidate_minute=int(m[2] or 0)
        if 1<=h<=12 and candidate_minute<60:
            hour,minute=h%12+(12 if m[3]=="p" else 0),candidate_minute
            explicit_clock=True
    else:
        m=re.search(r"\b(?:at|baje)\s+(\d{1,2}):(\d{2})\b",s)
        if m and int(m[1])<24 and int(m[2])<60:
            hour,minute=int(m[1]),int(m[2])
            explicit_clock=True
    if date is None:
        if not explicit_clock:
            return None
        date=ref.date()
        if dt.datetime.combine(date,dt.time(hour,minute),TZ)<ref:
            date+=dt.timedelta(days=1)
    return dt.datetime.combine(date,dt.time(hour,minute),TZ).isoformat()

INTENT = re.compile(r"\b(i (?:need to|have to|have got to|got to|gotta|must|will|should|am going to|plan to|ll|promised to)|i['’]ll|i['’]ve got to|remind me|my task|mujhe|mere ko|mujhko|main|mai)\b", re.I)
ACTION = re.compile(r"\b(submit|call|pay|send|finish|complete|apply|buy|book|prepare|email|review|visit|upload|renew|study|read|write|meet|collect|deliver|return|pick up|check|attend|download|register|schedule|clean|bring|go|make|practice|revise|learn|organize|fix|repair|pack|print|sign|arrange|cancel|reschedule|karna|karni|karunga|karungi|jana|jaana|bhej|dena|lena|bharna|jama)\b", re.I)
NEG = re.compile(r"\b(maybe|might|someday|yesterday|already|perhaps|kash|shayad|didn't|did not|don't need to|do not need to|no longer need to|won't|will not)\b", re.I)

# Clear scheduled commitments can be stated without "I need to".
EVENT = re.compile(r"\b(?:i have (?:a |an |my )?(?:meeting|appointment|exam|interview|class|presentation)|my (?:assignment|report|project|application|payment|exam|meeting|appointment|interview) is due|my (?:exam|meeting|appointment|interview) is)\b",re.I)
INCOMPLETE_END = re.compile(r"\b(?:need to|have to|got to|going to|plan to|promised to|should|must|will|submit|send|call|pay|buy|book|prepare|email|upload|collect|deliver|bring|complete|finish|the|a|an|my|our)\s*$",re.I)

def incomplete_commitment(text):
    normalized=normalize_language(text).strip()
    return bool(INTENT.search(normalized) and not NEG.search(normalized) and INCOMPLETE_END.search(normalized))

def extract_task(text, reference=None):
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"^(?:(?:hey\s+)?edith[, ]+|(?:nex|next)\s*[,.:;!?]\s*|nex\s+)","",text,flags=re.I)
    normalized = normalize_language(text)
    if NEG.search(normalized):
        return None
    due = parse_deadline(normalized, reference)
    if not (INTENT.search(normalized) and ACTION.search(normalized)):
        if not (EVENT.search(normalized) and due):
            return None
    priority = "high" if re.search(r"\b(urgent|urgently|important|asap)\b", text, re.I) else "normal"
    title = re.sub(r"^(?:remind me to|i (?:need to|have to|have got to|got to|gotta|must|will|should|am going to|plan to|ll|promised to)|i['’]ll|i['’]ve got to|mujhe|mere ko|mujhko)\s+", "", text, flags=re.I)
    return dict(title=title[:300], due=due, priority=priority, source=text[:500])

class Handler(BaseHTTPRequestHandler):
    server_version = "EDITH/2.7"
    def log_message(self, fmt, *args):
        pass
    def send(self, code, data, mime="application/json"):
        raw = json.dumps(data).encode() if mime == "application/json" else data
        self.send_response(code)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Content-Security-Policy", "default-src 'self'; script-src 'self'; style-src 'self'; connect-src 'self'; img-src 'self' data:; frame-ancestors 'none'")
        self.end_headers()
        self.wfile.write(raw)
    def authorized(self):
        return hmac.compare_digest(self.headers.get("Authorization", ""), "Bearer " + self.server.token)
    def do_GET(self):
        path = urlparse(self.path).path
        if path in ("/", "/app.js", "/style.css", "/manifest.json"):
            name = {"/":"index.html","/app.js":"app.js","/style.css":"style.css","/manifest.json":"manifest.json"}[path]
            mime = {"html":"text/html; charset=utf-8","js":"text/javascript","css":"text/css","json":"application/manifest+json"}[name.split(".")[-1]]
            return self.send(200, (ROOT/"static"/name).read_bytes(), mime)
        if not self.authorized():
            return self.send(401, {"error":"Authentication required"})
        if path == "/api/dashboard":
            params = parse_qs(urlparse(self.path).query)
            requested_version = params.get("version", [""])[0]
            try:
                after = max(0, int(params["after"][0])) if "after" in params else None
            except (ValueError, IndexError):
                return self.send(400, {"error":"Invalid event cursor"})
            with connect() as c:
                c.execute("BEGIN")
                version = ":".join(str(v) for v in c.execute("SELECT COUNT(*), COALESCE(SUM(revision),0) FROM tasks").fetchone())
                tasks = None if version == requested_version else [dict(r) for r in c.execute("SELECT * FROM tasks ORDER BY updated DESC")]
                reviews=[dict(r) for r in c.execute("SELECT * FROM voice_reviews ORDER BY created DESC")]
                latest = c.execute("SELECT COALESCE(MAX(id),0) FROM notifications").fetchone()[0]
                events = [] if after is None else [dict(r) for r in c.execute("SELECT * FROM notifications WHERE id>? ORDER BY id LIMIT 100", (after,))]
            return self.send(200, {"version":version,"tasks":tasks,"reviews":reviews,"events":events,"latest_event":latest,
                                  "timezone":str(TZ),"listener":self.server.listener.status,
                                  "voice_diagnostics":self.server.listener.snapshot()})
        if path == "/api/corrections":
            return self.send(200, {"corrections":speech_corrections()})
        if path == "/api/tasks":
            with connect() as c:
                rows = [dict(r) for r in c.execute("SELECT * FROM tasks ORDER BY updated DESC")]
            return self.send(200, {"tasks":rows, "timezone":str(TZ)})
        if path == "/api/events":
            try:
                after = max(0, int(parse_qs(urlparse(self.path).query).get("after", ["0"])[0]))
            except ValueError:
                return self.send(400, {"error":"Invalid cursor"})
            with connect() as c:
                events = [dict(r) for r in c.execute("SELECT * FROM notifications WHERE id>? ORDER BY id LIMIT 100", (after,))]
            return self.send(200, {"events":events})
        if path == "/api/status":
            with connect() as c:
                latest = c.execute("SELECT COALESCE(MAX(id),0) FROM notifications").fetchone()[0]
            return self.send(200, {"listener":self.server.listener.status if self.server.listener else "off", "timezone":str(TZ), "latest_event":latest,
                                  "voice_diagnostics":self.server.listener.snapshot() if self.server.listener else None})
        return self.send(404, {"error":"Not found"})
    def do_POST(self):
        if not self.authorized():
            return self.send(401, {"error":"Authentication required"})
        try:
            length = int(self.headers.get("Content-Length", 0))
            if not 0 < length <= 16384:
                raise ValueError("Invalid request size")
            data = json.loads(self.rfile.read(length))
            path = urlparse(self.path).path
            if path == "/api/tasks":
                result = create_task(data["title"], data.get("due"), data.get("priority","normal"), data.get("source"))
            elif path.startswith("/api/reviews/"):
                review_id=path.split("/")[-1]
                if data.get("operation")=="discard":
                    result=discard_voice_review(review_id)
                elif data.get("operation")=="approve":
                    result=create_task(data["title"],data.get("due"),data.get("priority","normal"),review_id=review_id)
                else:raise ValueError("Invalid review operation")
            elif path == "/api/voice-settings" and self.server.listener:
                seconds=set_pause_seconds(data["pause_seconds"])
                self.server.listener.pause_seconds=seconds
                result={"pause_seconds":seconds}
            elif path == "/api/corrections":
                op=data.get("operation","learn")
                if op=="learn":
                    result={"corrections":learn_speech(data["heard"],data["intended"])}
                elif op=="forget":
                    result={"corrections":forget_speech(data["heard"])}
                else:raise ValueError("Invalid correction operation")
            elif path.startswith("/api/tasks/"):
                result = update_task(path.split("/")[-1], data)
            elif path == "/api/interpret":
                result = {"task":extract_task(str(data["text"])[:1000])}
            elif path == "/api/listener" and self.server.listener:
                if not isinstance(data.get("enabled"), bool):
                    raise ValueError("enabled must be a boolean")
                self.server.listener.start() if data["enabled"] else self.server.listener.stop()
                result = {"status":self.server.listener.status}
            else:
                return self.send(404, {"error":"Not found"})
            self.send(200, result)
        except RuntimeError as e:
            self.send(409, {"error":str(e)})
        except (ValueError, KeyError, TypeError) as e:
            self.send(400, {"error":str(e)})
        except Exception:
            self.send(500, {"error":"Operation failed; check server configuration"})

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--listen", action="store_true", help="Enable local wake-word listener")
    args = p.parse_args()
    token = init()
    server = ThreadingHTTPServer((args.host,args.port), Handler)
    server.token = token
    server.listener = None
    from voice import Listener
    server.listener = Listener()
    if args.listen:
        server.listener.start()
    print(f"EDITH dashboard http://{args.host}:{args.port} | access token in {DATA / 'token'}", flush=True)
    try:
        server.stop_event = threading.Event()
        def tick():
            while not server.stop_event.is_set():
                try:
                    events = due_events()
                    import subprocess, sys
                    for event in events:
                        try:
                            subprocess.Popen([sys.executable, str(ROOT/"notify.py"), event["title"]],
                                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                        except OSError:
                            pass
                except sqlite3.Error:
                    pass
                server.stop_event.wait(10)
        threading.Thread(target=tick, daemon=True).start()
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.stop_event.set()
        if server.listener: server.listener.stop()
        server.server_close()

if __name__ == "__main__":
    main()
