from timing import *
def images(n,video=False):
    s=spec(n)
    m=mj.MjModel.from_xml_path(str(HERE/'maps'/f"{s['i']:02}.xml"))
    d=mj.MjData(m)
    trunk=m.body('trunk').id
    m.vis.quality.shadowsize=4096
    w,h=904,504
    m.vis.global_.offwidth=w;m.vis.global_.offheight=h
    cam=mj.MjvCamera();mj.mjv_defaultCamera(cam)
    cam.azimuth,cam.elevation,cam.distance=s['view']
    (out/'render').mkdir(exist_ok=True)
    contact=Image.new('RGB',(5*215,2*162),'white')
    with mj.Renderer(m,height=h,width=w) as renderer:
        for c,(a,b) in enumerate(zip(s['ys'],s['z'])):
            for tt in (np.r_[s['marks'],grid(s)] if video else s['marks']):
                k=at(a,b+tt)
                dest=frame(n,c,k)
                if video and dest.is_file():continue
                d.qpos[:]=a[k,15:];mj.mj_forward(m,d)
                assert abs(np.degrees(np.arccos(d.xmat[trunk,8]))-a[k,1])<1e-5
                cam.lookat[:]=[*d.qpos[:2],d.qpos[2]-.014]
                renderer.update_scene(d,camera=cam)
                im=Image.fromarray(renderer.render())
                im.save(dest,quality=97,subsampling=0)
                if not video:
                    contact.paste(im.crop((115,0,789,504)).resize((214,160)),(s['marks'].index(tt)*215,c*162))
    if not video:contact.save(out/f'c{n}.jpg',quality=94)
    return n
if __name__=='__main__':
    for n in range(1,7):print(images(n,len(sys.argv)>1),flush=True)