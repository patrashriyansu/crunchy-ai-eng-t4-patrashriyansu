import numpy as np
from web_common import ROOT, serve

m = np.load(ROOT/"demo_model.npz")
def linear(x,k):
    return x @ m[k+".weight"].T + m[k+".bias"]
def norm(x,k):
    return (x-x.mean(axis=-1,keepdims=True))/np.sqrt(x.var(axis=-1,keepdims=True)+1e-5)*m[k+".weight"]+m[k+".bias"]
def predict(data):
    tokens = [int(t.strip()) for t in str(data["tokens"]).split(",")]
    if len(tokens)!=8 or any(t<0 or t>=16 for t in tokens):
        raise ValueError("Enter exactly eight comma-separated integers from 0 to 15")
    x = m["emb.weight"][tokens][None,:,:] + m["pos"]
    for i in range(2):
        k = f"layers.{i}."
        q,k1,v = linear(x,k+"attn.qkv").reshape(1,8,3,4,16).transpose(2,0,3,1,4)
        a = q @ k1.transpose(0,1,3,2) / 4
        a = np.exp(a-a.max(axis=-1,keepdims=True)); a /= a.sum(axis=-1,keepdims=True)
        out = (a @ v).transpose(0,2,1,3).reshape(1,8,64)
        x = norm(x+linear(out,k+"attn.out"),k+"n1")
        x = norm(x+linear(np.maximum(linear(x,k+"ff.0"),0),k+"ff.2"),k+"n2")
    pred = linear(x,"head").argmax(axis=-1)[0].tolist()
    return {"input":tokens,"model_prediction":pred,"expected":tokens[::-1],"correct":pred==tokens[::-1]}
if __name__ == "__main__":
    serve("Transformer sequence reversal","Two trained self-attention layers with learned positional embeddings.",
          [{"name":"tokens","label":"Eight tokens (0–15)","value":"1,2,3,4,5,6,7,8"}],predict,
          {"Training results":"results.json","Paper review":"SUMMARY.md","Reproduction gap":"REPRO_GAP.md"})
