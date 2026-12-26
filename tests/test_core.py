import datetime as dt
import os
import tempfile
import unittest
from pathlib import Path
import app
from speaker import cosine

class CoreTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.old = app.DATA
        app.DATA = Path(self.temp.name)
        app.init()
        self.ref = dt.datetime(2026,12,26,10,0,tzinfo=app.TZ)
    def tearDown(self):
        app.DATA = self.old
        self.temp.cleanup()
    def test_dates(self):
        self.assertEqual(app.parse_deadline("in three days",self.ref)[:10],"2026-12-29")
        self.assertEqual(app.parse_deadline("by Friday",self.ref)[:10],"2027-01-01")
        self.assertEqual(app.parse_deadline("kal",self.ref)[:10],"2026-12-27")
        self.assertEqual(app.parse_deadline("in 2 hours",self.ref)[:16],"2026-12-26T12:00")
        self.assertEqual(app.parse_deadline("2027-01-04 at 6 pm",self.ref)[11:16],"18:00")
    def test_intent(self):
        self.assertIsNotNone(app.extract_task("I need to submit my assignment tomorrow",self.ref))
        self.assertIsNone(app.extract_task("My friend submitted his report yesterday",self.ref))
        self.assertIsNone(app.extract_task("Maybe I should buy a laptop someday",self.ref))
        self.assertIsNotNone(app.extract_task("mujhe assignment kal submit karna hai",self.ref))
        self.assertEqual(app.extract_task("मुझे तीन दिन में असाइनमेंट जमा करना है",self.ref)["due"][:10],"2026-12-29")
    def test_update_conflict(self):
        t = app.create_task("Call teacher")
        u = app.update_task(t["id"],{"revision":1,"status":"done"})
        self.assertEqual(u["revision"],2)
        with self.assertRaises(RuntimeError):
            app.update_task(t["id"],{"revision":1,"status":"open"})
    def test_reminders(self):
        due = (app.now()+dt.timedelta(minutes=5)).isoformat()
        app.create_task("Call",due)
        self.assertEqual(len(app.due_events()),1)
        self.assertEqual(app.due_events(),[])
        with app.connect() as c:
            self.assertEqual(c.execute("SELECT count(*) FROM notifications").fetchone()[0],1)
    def test_cosine(self):
        self.assertAlmostEqual(cosine([1,0],[1,0]),1)
        self.assertEqual(cosine([],[]),-1)

if __name__ == "__main__": unittest.main()
