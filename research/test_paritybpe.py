import unittest
from paritybpe import BPE,train,LANGS
class TestBPE(unittest.TestCase):
    def test_roundtrip_all_modes(self):
        rows=[dict(zip(LANGS,["Hello world","Webale nnyo","Agandi","Itye nining"]))]*3
        for mode in ("pooled","balanced","parity"):
            a=train(rows,mode,270);b=train(rows,mode,270)
            self.assertEqual(a.merges,b.merges)
            for text in ["","ŋŋenda  ku ssomero","👋🏾\nLuganda","a\t b"]:
                self.assertEqual(a.decode(a.encode(text)),text)
    def test_byte_vocab(self):
        self.assertEqual(BPE([]).encode("A"),[65])
        self.assertEqual(BPE([]).decode([65]),"A")
if __name__=="__main__":unittest.main()
