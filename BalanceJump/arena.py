"""Two-dimensional MuJoCo arenas. No map or operator state is passed to the motor policy."""
import math
from pathlib import Path
import xml.etree.ElementTree as ET
import mujoco as mj
import numpy as np
from terrain import Course, vec

ROOT = Path(__file__).resolve().parent
ARENAS = {"scree":"Gravel Trench", "ridge":"Cross Ridges", "paving":"Split Paving",
          "islands":"Staggered Plateaus", "basin":"Composite Hills"}
TRAIN_SEED = 61807
RADIUS = 4.5
N = 181
COLORS = ("#917150","#39796d","#617fa2","#9c633e","#52768a")
PALETTES = [(".45 .36 .26",".50 .41 .31"),(".19 .42 .38",".22 .47 .43"),
            (".33 .43 .56",".36 .47 .61"),(".32 .35 .38",".37 .40 .43"),
            (".25 .37 .42",".29 .43 .48")]


def smooth(x):
    t = np.clip(x,0,1)
    return t*t*(3-2*t)


class Arena:
    surface_z=staticmethod(Course.surface_z)
    def __init__(self, kind, seed=TRAIN_SEED, difficulty=1.):
        self.kind, self.seed = kind, int(seed)
        self.index = list(ARENAS).index(kind)
        self.color = COLORS[self.index]
        self.radius = RADIUS
        rng=np.random.default_rng([self.seed%2**32, self.index, 902])
        f=rng.uniform
        a=f(-math.pi,math.pi)
        axes=np.linspace(-RADIUS,RADIUS,N)
        x,y=np.meshgrid(axes,axes)
        u=x*math.cos(a)-y*math.sin(a)
        v=x*math.sin(a)+y*math.cos(a)
        r=np.hypot(x,y)
        self.blocks=[]
        noise=rng.uniform(-1.,1.,x.shape)
        ripple=np.sin(f(3.,5.)*u+f(-2,2))*np.cos(f(2.,4.)*v)
        if kind=="scree":
            # Short-wavelength cobbles broken up by oblique drainage hollows.
            channel=np.exp(-np.square(np.sin(2.15*v+.9*np.sin(2*u))/.32))
            z=f(.004,.008)*noise+f(.006,.014)*ripple-f(.012,.024)*channel
        elif kind=="ridge":
            z=f(.043,.070)*np.sin(2.95*u+.65*np.sin(v*2.))+f(.021,.042)*np.sin(4*v+.4*u)+.002*noise
        elif kind=="paving":
            size=f(.29,.43)
            j=np.floor(v/size).astype(int)
            i=np.floor(u/size+.5*(j%2)).astype(int)
            z=rng.uniform(-.012,.012,(64,64))[i+32,j+32]+.009*ripple+.0015*noise
        elif kind=="islands":
            z=.001*noise
        else:
            z=.046*np.sin(2.3*v+.5*u)+.029*np.sin(3.3*u-1.1*v)+.011*ripple+.003*noise
        if kind in ("islands","basin"):
            for ix in range(-3,4):
                for iy in range(-3,4):
                    if ix==iy==0 or f(0,1)<(.24 if kind=="islands" else .54):
                        continue
                    cx=ix*1.23+f(-.09,.09)
                    cy=iy*1.23+f(-.09,.09)
                    sx,sy=f(.19,.35),f(.17,.32)
                    ang=f(-.72,.72)
                    height=f(.018,.047) if kind=="islands" else f(.013,.035)
                    dx,dy=x-cx,y-cy
                    du=dx*math.cos(ang)+dy*math.sin(ang)
                    dv=dy*math.cos(ang)-dx*math.sin(ang)
                    fade=smooth((np.maximum(abs(du)-sx,abs(dv)-sy)-.08)/.30)
                    base=z[round((cy+RADIUS)/.05),round((cx+RADIUS)/.05)]*.55
                    z=fade*z+(1.-fade)*base
                    self.blocks.append((cx,cy,sx,sy,ang,base*difficulty,height*difficulty))
        z=z*smooth((r-.43)/.55)*difficulty
        self.grid=z
        self.low,self.high=float(z.min()),float(z.max())
        self.mu=float(f(.84,1.09))
        top=max([self.high]+[b[-2]+b[-1] for b in self.blocks])
        self.description=f"9 × 9 m    Relief {1000*(top-self.low):.0f} mm    Blocks {len(self.blocks)}"
        root=ET.parse(ROOT/'scene.xml').getroot()
        assets=root.find("asset")
        world=root.find("worldbody")
        plane=world.find("geom[@name='floor']")
        ground={k:plane.get(k) for k in ('group','contype','conaffinity','solref','solimp')}
        ground.update(friction=vec(self.mu,.0015,.0001),priority="1",condim="4")
        plane.set("pos","0 0 -.55")
        root.find("visual/map").attrib.update(fogstart="17",fogend="35",shadowclip="10",zfar="65")
        c1,c2=PALETTES[self.index]
        ET.SubElement(assets,"texture",name="arena_grid",type="2d",builtin="checker",
                      rgb1=c1,rgb2=c2,width="128",height="128")
        ET.SubElement(assets,"material",name="arena_mat",texture="arena_grid",texuniform="true",
                      texrepeat="2 2",specular="0")
        # MJCF elevation is read north-to-south. Use a fixed zero at the launch disk.
        dz=max(self.high-self.low,.000001)
        heights=(z[::-1]-self.low)/dz
        ET.SubElement(assets,"hfield",name="field",nrow=str(N),ncol=str(N),
                      size=vec(RADIUS,RADIUS,dz,.065),
                      elevation=" ".join("%.7g"%h for h in heights.ravel()))
        ET.SubElement(world,"geom",ground,name="field",type="hfield",hfield="field",
                      material="arena_mat",pos=vec(0,0,self.low))
        for idx,(cx,cy,sx,sy,angle,base,height) in enumerate(self.blocks):
            ET.SubElement(world,"geom",ground,name=f"obstacle{idx}",type="box",
                          pos=vec(cx,cy,base+height-.03),size=vec(sx,sy,.03),
                          euler=vec(0,0,angle),material="step_mat")
        for sign in (-1,1):
            for i in range(2):
                xp,yp=(sign*4.52,0) if i==0 else (0,sign*4.52)
                dims=(.02,4.54,.21) if i==0 else (4.54,.02,.21)
                ET.SubElement(world,"geom",type="box",pos=vec(xp,yp,-.13),size=vec(*dims),
                              rgba=".99 .67 .24 1",contype="0",conaffinity="0")
        self.xml=ET.tostring(root,encoding="unicode")

    def model(self):
        return mj.MjModel.from_xml_string(self.xml)


if __name__=="__main__":
    for key in ARENAS:
        c=Arena(key)
        m=c.model()
        d=mj.MjData(m)
        mj.mj_forward(m,d)
        assert abs(c.surface_z(m,d,0,0))<1e-6
        print(key,c.description,round(c.mu,3),m.ngeom)
