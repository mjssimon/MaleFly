from __future__ import annotations

from dataclasses import dataclass
import numpy as np

ACTIONS = np.array([[-1,0],[1,0],[0,-1],[0,1]], dtype=np.int8)  # up,down,left,right

@dataclass
class Step:
    obs: np.ndarray
    reward: float
    done: bool
    info: dict

class MicroPacman:
    """Small deterministic maze task for connectome-controller experiments.

    It intentionally tests navigation/avoidance rather than arcade emulation fidelity.
    """
    def __init__(self, size: int = 9, max_steps: int = 80, seed: int = 0, ghost: bool = True):
        assert size >= 7 and size % 2 == 1
        self.size=size; self.max_steps=max_steps; self.rng=np.random.default_rng(seed); self.use_ghost=ghost
        self.walls=np.zeros((size,size), dtype=bool)
        self.walls[[0,-1],:]=True; self.walls[:,[0,-1]]=True
        # plus-shaped interior with doors
        mid=size//2
        self.walls[mid,2:-2]=True; self.walls[2:-2,mid]=True
        self.walls[mid,1]=False; self.walls[mid,-2]=False; self.walls[1,mid]=False; self.walls[-2,mid]=False
        self.walls[mid,mid]=False
        self.free=np.argwhere(~self.walls)
        self.reset()

    def _sample_free(self, exclude=()):
        excluded={tuple(x) for x in exclude}
        choices=[p for p in self.free if tuple(p) not in excluded]
        return np.array(choices[self.rng.integers(len(choices))], dtype=np.int16)

    def reset(self):
        self.pac=self._sample_free()
        self.food=self._sample_free([self.pac])
        self.ghost=self._sample_free([self.pac,self.food]) if self.use_ghost else np.array([-99,-99],dtype=np.int16)
        self.t=0; self.score=0.0; self.foods=0
        return self.observe()

    def observe(self):
        # 12 biologically-agnostic task channels: signed food/ghost bearing + immediate obstacles.
        denom=max(1,self.size-2)
        food=(self.food-self.pac)/denom
        ghost=(self.ghost-self.pac)/denom if self.use_ghost else np.zeros(2)
        walls=[]
        for d in ACTIONS:
            q=self.pac+d
            walls.append(float(self.walls[tuple(q)]))
        # four one-hot-ish directional food/ghost salience channels improve SNN encoding locality.
        food_dir=np.maximum(0.0, np.array([-food[0],food[0],-food[1],food[1]],dtype=np.float32))
        ghost_dir=np.maximum(0.0, np.array([-ghost[0],ghost[0],-ghost[1],ghost[1]],dtype=np.float32))
        return np.concatenate([food_dir, ghost_dir, np.asarray(walls,dtype=np.float32)]).astype(np.float32)

    def _ghost_move(self):
        if not self.use_ghost: return
        # 70% chase, 30% random legal action.
        legal=[]
        for i,d in enumerate(ACTIONS):
            q=self.ghost+d
            if not self.walls[tuple(q)]: legal.append((i,q))
        if not legal: return
        if self.rng.random()<0.7:
            _,q=min(legal,key=lambda iq: np.abs(iq[1]-self.pac).sum())
        else:
            _,q=legal[self.rng.integers(len(legal))]
        self.ghost=q.copy()

    def step(self, action:int)->Step:
        self.t+=1
        reward=-0.01
        q=self.pac+ACTIONS[int(action)]
        if self.walls[tuple(q)]:
            reward-=0.06
        else:
            self.pac=q
        if np.array_equal(self.pac,self.food):
            reward+=1.0; self.foods+=1
            self.food=self._sample_free([self.pac,self.ghost])
        self._ghost_move()
        done=False
        if self.use_ghost and np.array_equal(self.pac,self.ghost):
            reward-=1.0; done=True
        if self.t>=self.max_steps: done=True
        self.score+=reward
        return Step(self.observe(),float(reward),done,{"foods":self.foods,"score":self.score})
