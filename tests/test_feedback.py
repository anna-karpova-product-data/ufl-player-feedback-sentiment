import unittest
from feedback import deduplicate,topic,evaluate
class Tests(unittest.TestCase):
    def test_dedup(self):self.assertEqual(len(deduplicate([('hello','neutral'),(' Hello ','neutral')])),1)
    def test_multiple_topics(self):self.assertEqual(topic('controls and matchmaking'),['matchmaking','controls'])
    def test_unknown_topic(self):self.assertEqual(topic('hello'),['unclassified'])
    def test_counts_and_matrix(self):
        r=evaluate();self.assertEqual(sum(map(sum,r['confusion_matrix'])),r['ordinary_test_n'])
if __name__=='__main__':unittest.main()
