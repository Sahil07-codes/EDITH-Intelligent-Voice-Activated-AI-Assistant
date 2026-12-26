import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.error
import urllib.request
import socket
from pathlib import Path
from html.parser import HTMLParser
import re

ROOT=Path(__file__).resolve().parents[1]

class HTTPTests(unittest.TestCase):
    def test_dashboard_api_and_version(self):
        with tempfile.TemporaryDirectory() as data:
            with socket.socket() as sock:
                sock.bind(("127.0.0.1",0));port=sock.getsockname()[1]
            base=f"http://127.0.0.1:{port}"
            proc=subprocess.Popen([sys.executable,str(ROOT/"app.py"),"--port",str(port)],
                                  cwd=ROOT,env={**os.environ,"TASK_DATA":data},stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
            try:
                for i in range(60):
                    try:
                        page=urllib.request.urlopen(base,timeout=1).read()
                        break
                    except OSError:
                        time.sleep(.1)
                else:
                    self.fail("Service did not start")
                self.assertIn(b"EDITH",page)
                self.assertIn(b"NEX",page)
                token=(Path(data)/"token").read_text()
                def call(path,body=None,auth=True):
                    headers={"Content-Type":"application/json"}
                    if auth:headers["Authorization"]="Bearer "+token
                    request=urllib.request.Request(base+path,data=json.dumps(body).encode() if body is not None else None,headers=headers)
                    with urllib.request.urlopen(request,timeout=3) as r:
                        return json.load(r)
                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    call("/api/dashboard",auth=False)
                self.assertEqual(ctx.exception.code,401)
                info=call("/api/dashboard")
                self.assertEqual(info["tasks"],[])
                self.assertEqual(info["version"],"0:0")
                self.assertIsNone(call("/api/dashboard?version=0%3A0")["tasks"])
                extracted=call("/api/interpret",{"text":"EDITH remind me to send my report tomorrow at six p m"})["task"]
                self.assertIn("send my report",extracted["title"])
                t=call("/api/tasks",extracted)
                d=call("/api/dashboard?version=0%3A0")
                self.assertEqual(d["tasks"][0]["title"],t["title"])
                self.assertEqual(d["version"],"1:1")
                self.assertIsNone(call("/api/dashboard?version=1%3A1")["tasks"])
                call("/api/tasks/"+t["id"],{"revision":1,"status":"done"})
                d=call("/api/dashboard?version=1%3A1")
                self.assertEqual(d["tasks"][0]["status"],"done")
                self.assertEqual(d["version"],"1:2")
                self.assertEqual(call("/api/dashboard")["voice_diagnostics"]["mode"],"fast_wake")
                self.assertEqual(call("/api/dashboard")["voice_diagnostics"]["wake_word"],"NEX")
                self.assertEqual(call("/api/corrections")["corrections"],[])
                self.assertEqual(call("/api/corrections",{"heard":"sign mint","intended":"assignment"})["corrections"][0]["intended"],"assignment")
                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    call("/api/corrections",auth=False)
                self.assertEqual(ctx.exception.code,401)
                self.assertEqual(call("/api/voice-settings",{"pause_seconds":4})["pause_seconds"],4)
                self.assertEqual(call("/api/dashboard")["voice_diagnostics"]["pause_seconds"],4)
                self.assertEqual(call("/api/corrections",{"operation":"forget","heard":"sign mint"})["corrections"],[])
                # The local environment lacks the microphone dependencies; starting
                # must never block on a legacy owner enrollment.
                self.assertNotEqual(call("/api/listener",{"enabled":True})["status"],"Enrollment required")
            finally:
                proc.terminate()
                proc.wait(timeout=5)
    def test_dashboard_id_contract(self):
        class Collector(HTMLParser):
            def __init__(self):super().__init__();self.ids=[]
            def handle_starttag(self,tag,attrs):
                a=dict(attrs)
                if "id" in a:self.ids.append(a["id"])
        c=Collector()
        c.feed((ROOT/"static/index.html").read_text(encoding="utf-8"))
        self.assertEqual(len(c.ids),len(set(c.ids)))
        js=(ROOT/"static/app.js").read_text(encoding="utf-8")
        for item in re.findall(r'\bel\("([^"]+)"\)',js):
            self.assertIn(item,c.ids)

if __name__=="__main__":unittest.main()
