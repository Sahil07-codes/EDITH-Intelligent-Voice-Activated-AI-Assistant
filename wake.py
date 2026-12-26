"""EDITH explicit voice command gate, independent of speaker enrollment."""
import re
import time
from app import parse_deadline, incomplete_commitment

WAKE_WINDOW = 15.0  # idle time allowed, renewed while a real command is spoken
from wake_config import WAKE_PATTERN as WAKE

TRIM = " \t\r\n,.;:!?"
TRIVIAL = {"hello","hi","hey","how are you","thank you","thanks","good morning","good evening","good night","yes","no","okay","ok","please","are you there","can you hear me","hello there"}
CANCEL = {"cancel","never mind","nevermind","forget it","cancel command","cancel this command"}
STOP = {"pause listening","stop listening","disable listening","stop recording","pause recording"}
PROMPT = re.compile(r"^(?:(?:please\s+)?(?:remind me to|remind me|add (?:a |this |new )?task(?:\s+(?:to|that|is))?|save (?:a |this |new )?task(?:\s+(?:to|that|is))?|create (?:a |this |new )?task(?:\s+(?:to|that|is))?|this is my task|my task is|note that|remember that)\b[\s,.:;-]*)",re.I)
COMMIT = re.compile(r"^(?:i\s+(?:need to|have to|have got to|got to|gotta|must|will|should|am going to|plan to|ll|promised to|have got to)|i['’]ll|i['’]ve got to|mujhe|mere ko|mujhko|मुझे)(?:\s+|$)",re.I)
LEADING_DAY = re.compile(r"^(?:today|tomorrow|tonight|day after tomorrow|aaj|kal|parso|आज|कल|परसों)\b[\s,.:;-]*",re.I)
# Only remove time from a title when we have actually parsed a deadline.
TRAILING_DAY = re.compile(r"\s+(?:(?:by|on|before|until)\s+)?(?:today|tomorrow|tonight|day after tomorrow|monday|tuesday|wednesday|thursday|friday|saturday|sunday|aaj|kal|parso|आज|कल|परसों)\s*$",re.I)
TEMPORAL_ONLY = re.compile(r"^(?:today|tomorrow|tonight|day after tomorrow|aaj|kal|parso|आज|कल|परसों|(?:at|by|on)\s+.+)$",re.I)
QUESTION = re.compile(r"^(?:what(?:'s| is| are| do| does| did| time)|who (?:is|are|was)|how (?:are|is|do|does|much|many|long|can)|why (?:is|are|did|does)|where (?:is|are|was|do)|can you (?:hear|tell|explain))\b",re.I)


def normalize(text):
    return re.sub(r"\s+"," ",str(text or "")).strip(TRIM)


DANGLING = re.compile(r"\b(?:and|or|because|before|until|by|at|from|with|for|of|to|the|a|an|my|our|your|their|that)\s*$",re.I)

def needs_continuation(text):
    """A trailing conjunction/deadline introducer suggests more speech is coming."""
    t=normalize(text)
    return bool(t and (incomplete_commitment(t) or DANGLING.search(t)))

def task_from_command(text, reference=None):
    """A wake word explicitly means save, so no intent vocabulary is required."""
    source=normalize(text)
    body=PROMPT.sub("",source).strip(TRIM)
    if not body or body.lower() in TRIVIAL or QUESTION.search(body):
        return None
    if TEMPORAL_ONLY.fullmatch(body) or needs_continuation(body):
        return None
    due=parse_deadline(body,reference)
    title=body
    if due:
        title=LEADING_DAY.sub("",title)
    title=COMMIT.sub("",title).strip(TRIM)
    if due:
        title=TRAILING_DAY.sub("",title).strip(TRIM)
    title=re.sub(r"^done\b","Complete",title,flags=re.I)
    if not title or title.casefold() in TRIVIAL or not re.search(r"[^\W\d_]",title):
        return None
    # Explicit dictation is allowed to contain a single useful noun.
    priority="high" if re.search(r"\b(urgent|urgently|important|asap)\b",body,re.I) else "normal"
    return {"title":title[0].upper()+title[1:300],"due":due,"priority":priority,"source":source[:4000]}


class WakeSession:
    """Consume exactly one task per wake word, with a bounded command window."""
    def __init__(self, window=WAKE_WINDOW):
        self.window=window
        self.clear()
    def clear(self):
        self.deadline=None
        self.pending=""
    def remaining(self, at=None):
        at=time.monotonic() if at is None else at
        return max(0,self.deadline-at) if self.deadline is not None else 0
    def expire(self,at=None):
        if self.deadline is not None and self.remaining(at)<=0:
            self.clear()
            return True
        return False
    def activate(self,at=None):
        self.deadline=(time.monotonic() if at is None else at)+self.window
        self.pending=""
    def touch(self,at=None):
        """Renew only an already activated session, never open one."""
        if self.deadline is not None:
            self.deadline=(time.monotonic() if at is None else at)+self.window
    def process(self,text,at=None,reference=None,allow_wake=True,transform=None):
        at=time.monotonic() if at is None else at
        expired=self.expire(at)
        text=normalize(text)
        if not text:
            return {"kind":"empty","woke":False,"expired":expired}
        m=WAKE.match(text) if allow_wake else None
        woke=bool(m)
        if woke:
            self.deadline=at+self.window
            self.pending=""
            body=text[m.end():].strip(TRIM)
            if not body:
                return {"kind":"armed","woke":True,"expired":expired}
        elif self.deadline is not None:
            body=text
        else:
            return {"kind":"ignored","woke":False,"expired":expired}
        if body.casefold() in CANCEL:
            self.clear()
            return {"kind":"cancel","woke":woke,"expired":expired}
        if body.casefold() in STOP:
            self.clear()
            return {"kind":"stop","woke":woke,"expired":expired}
        raw_command=(self.pending+" "+body).strip()[:4000]
        command=normalize(transform(raw_command))[:4000] if transform else raw_command
        task=task_from_command(command,reference)
        if task:
            self.clear()
            task["source"]=raw_command[:4000]  # preserve actual ASR before user-approved correction
            return {"kind":"task","woke":woke,"expired":expired,"task":task,"command":command,"raw_command":raw_command}
        # Keep incomplete commands, not greetings/questions, during the same window.
        candidate=PROMPT.sub("",command).strip(TRIM)
        if candidate and candidate.casefold() not in TRIVIAL and not QUESTION.search(candidate):
            self.pending=raw_command
        return {"kind":"incomplete","woke":woke,"expired":expired}
