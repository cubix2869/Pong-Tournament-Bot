import chaser_ai
_pv={}
def predictor(p,o,b,ts):
    """tracks velocity, predicts wall-folded arrival, centres paddle on it (no aiming)"""
    W,H=ts; left=p.pos[0]<W/2
    bx=b.pos[0]+b.size[0]/2; by=b.pos[1]+b.size[1]/2
    pr=_pv.get(left); _pv[left]=(bx,by)
    pc=p.pos[1]+p.size[1]/2
    if pr is None: return "up"
    vx,vy=bx-pr[0],by-pr[1]
    if abs(vx)>30 or (vx<0)!=left and vx!=0: goal=H/2
    elif vx==0: goal=H/2
    else:
        tx=p.pos[0]+p.size[0]+7.5 if left else p.pos[0]-7.5
        t=abs((bx-tx)/vx)
        lo=7.5;sp=H-15
        u=(by+vy*t-lo)%(2*sp)
        if u>sp:u=2*sp-u
        goal=lo+u
    if goal<pc-.5: return "up"
    if goal>pc+.5: return "down"
    return None
def center(p,o,b,ts):
    c=p.pos[1]+p.size[1]/2
    return "down" if c<ts[1]/2-1 else ("up" if c>ts[1]/2+1 else None)

# ---- opponents with exploitable habits ---------------------------------
def _pred_y(p,b,ts,store,key):
    W,H=ts; left=p.pos[0]<W/2
    bx=b.pos[0]+b.size[0]/2; by=b.pos[1]+b.size[1]/2
    pr=store.get(key); store[key]=(bx,by)
    if pr is None: return None,0
    vx,vy=bx-pr[0],by-pr[1]
    if abs(vx)>30 or vx==0 or ((vx<0)!=left): return None,vx
    tx=p.pos[0]+p.size[0]+7.5 if left else p.pos[0]-7.5
    t=abs((bx-tx)/vx); lo=7.5; sp=H-15
    u=(by+vy*t-lo)%(2*sp)
    if u>sp: u=2*sp-u
    return lo+u,vx
def _go(pc,goal):
    if goal<pc-.5: return "up"
    if goal>pc+.5: return "down"
    return None
_lz={}
def late_predictor(p,o,b,ts):
    """predictor that only reacts once the ball crosses into its half"""
    g,vx=_pred_y(p,b,ts,_lz,p.pos[0]<ts[0]/2)
    pc=p.pos[1]+p.size[1]/2; bx=b.pos[0]+b.size[0]/2
    mine=(bx<ts[0]/2) if p.pos[0]<ts[0]/2 else (bx>ts[0]/2)
    if g is None or not mine: return None
    return _go(pc,g)
def deadzone_chaser(p,o,b,ts):
    pc=p.pos[1]+p.size[1]/2; by=b.pos[1]+b.size[1]/2
    if abs(pc-by)<25: return None
    return "down" if pc<by else "up"
_cz={}
def corner_predictor(p,o,b,ts):
    """predicts intercepts but parks near the top between shots"""
    g,vx=_pred_y(p,b,ts,_cz,p.pos[0]<ts[0]/2)
    pc=p.pos[1]+p.size[1]/2
    return _go(pc, 60 if g is None else g)
_ez={}
def fixed_offset(p,o,b,ts):
    """predicts and always hits with a point 20px below paddle centre"""
    g,vx=_pred_y(p,b,ts,_ez,p.pos[0]<ts[0]/2)
    pc=p.pos[1]+p.size[1]/2
    return _go(pc, ts[1]/2 if g is None else g-20)
