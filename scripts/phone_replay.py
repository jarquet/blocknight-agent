"""Replay a whole match from its seed alone, with the game's own draw.

    python -m scripts.phone_replay SEED      (seeds: runs/phone/pieces.jsonl; prints the end of the match, to compare with matches_dial.csv)

When a match ends because the next piece cannot come in, the phone also counts the odds of that piece in its evidence. A replay can
part from the phone when two placements are nearly equal, because the PC rounds differently: check it against the recorded pieces.
"""
import sys,math,time,torch
from eval.harness import zen_rules
from sim.vectorized import env as V
from train.adversary import dial as D, game as G, win as W
from train.adversary.model import encode, load_adversary, load_player
GG=-7046029254386353131; C1=-4658895280553007687; C2=-7723592293110705685
def shr(x,k): return (x>>k)&((1<<(64-k))-1)
def mix(z):
    z=z+GG; z=(z^shr(z,30))*C1; z=(z^shr(z,27))*C2; return z^shr(z,31)
def draw(seed,pos,p):
    u=shr(mix(mix(seed^0x4F444453)+pos*GG),11).double()*2.0**-53
    return (u.unsqueeze(1)>=p.cumsum(1)/p.sum(1,keepdim=True)).sum(1).clamp(max=6)
player=load_player('train/adversary/checkpoints/player_nohold1.pt'); adv=load_adversary('train/adversary/checkpoints/adversary_dial_nohold.pt')
seed=int(sys.argv[1]); ev=0.; out=''; dial=0.0335
def deal(turn,_):
    global ev,out
    if int(turn.b.pieces[0])==0: return torch.tensor([0])
    o=D.odds(G.values(adv,*encode(turn.b,turn.pen,adv.context,turn.cap)),torch.ones(1,dtype=torch.int64),torch.tensor([dial],dtype=torch.float64))
    x=int(draw(torch.tensor([seed]),turn.b.pieces.long()+1,o)[0]); ev+=math.log10(float(o[0,x])*7); out+=str(x); return torch.tensor([x])
G.EXACT=True; t=time.time()
arena=G.Arena(V.reset(zen_rules([seed]),'cpu'),D.COUNT,[(1,G.Uniform(3))],'cpu',4800)
end='cap'
with torch.no_grad():
    while int(arena.b.pieces[0])<4800:
        arena.deal(None,deal); s_,aft,q,_,_=W.placements(player,arena.b,arena.pen,4800)
        after=aft.after.take(G.chosen_row(q,s_,aft,1))
        if bool(G.topped_out(after)): end='topped out'; print('at',int(after.pieces[0])); break
        arena.advance(after)
        k=int(arena.b.pieces[0])
        if k%200==0: print(k,round(ev,3),round(time.time()-t),flush=True); open(f'runs/phone/finish_{seed}.txt','w').write(out)
open(f'runs/phone/finish_{seed}.txt','w').write(out)
print('END',end,'pieces',int(arena.b.pieces[0]),'lines',int(arena.b.lines[0]),'evidence',round(ev,3),'shapes',len(out))
