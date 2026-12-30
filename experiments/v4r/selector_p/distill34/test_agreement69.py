import unittest
import agreement69 as q


class Vote(unittest.TestCase):
    def test_final_switch(self):
        e=[(12,'a','b',2),(13,'c','d',4)]
        self.assertEqual(q.route(e,(3,'rule',False)),('b',2,1))
        self.assertEqual(q.route(e,(3,'wait',False)),('c',2,1))
        self.assertEqual(q.route(e,(3,'anchor',False)),(None,2,1))
        self.assertEqual(q.route([],(3,'wait',False)),(None,-1,0))

    def test_waiting_is_choice(self):
        e=[(12,None,'x',3),(13,None,'y',0),(15,'a','z',1)]
        self.assertEqual(q.route(e,(3,'rule',True)),('a',3,0))
        self.assertEqual(q.route(e,(4,'rule',True)),('x',3,1))
        e=[(12,'x',None,0),(13,'y',None,4),(16,None,'b',2)]
        self.assertEqual(q.route(e,(3,'rule',False)),('b',0,1))
        self.assertEqual(q.route(e,(3,'wait',False)),('y',0,1))

    def test_same(self):
        e=[(12,'a','a',1),(13,'b','b',0)]
        self.assertEqual(q.route(e,(3,'anchor',False)),('a',-1,0))
        self.assertEqual(q.route(e,(3,'anchor',True)),(None,1,1))
        self.assertEqual(q.route(e,(3,'wait',True)),(None,1,2))
        self.assertEqual(len(set(map(q.method,q.MODES))),12)

    def test_past_only(self):
        def data():
            yield (12,'a','b',4)
            raise RuntimeError('lookahead')
        for m in q.MODES:self.assertEqual(q.route(data(),m),('a',4,0))

    def test_fail_closed(self):
        for e in [(12,None,None,1),(12,None,'b',5)]:
            with self.assertRaises(ValueError):q.route([e],(3,'wait',True))
        with self.assertRaises(ValueError):q.route([],(2,'anchor',True))

if __name__=='__main__':unittest.main()
