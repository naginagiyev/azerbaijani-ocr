import numpy as np

def ctc_greedy(logits, itos, blank=0):
    ids = np.asarray(logits).argmax(-1)
    keep = (ids != blank) & np.concatenate([[True], ids[1:] != ids[:-1]])
    return "".join(itos[i] for i in ids[keep])
