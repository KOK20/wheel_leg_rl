"""Render one PPO + PD trajectory from two synchronized cameras."""
from math import degrees
import imageio_ffmpeg as video
from PIL import Image, ImageDraw
import mujoco as mj
from controllers import DualRobot
from replay import BG, CYAN, MUTED, WHITE, camera, text, ROOT


def segment(writer, index, label, speed, yaw):
    pivot = index == 3
    r = DualRobot(controller='ppo_pd')
    opt = mj.MjvOption()
    opt.geomgroup[3] = 0
    cams = [camera(r.m,125,-15,.68,0), camera(r.m,90,-90,.55,1)]
    r.fast = True
    r.target_v = speed or r.drive_command(0)
    for _ in range(270):
        r.step()
    origin = r.d.qpos[:2].copy()
    peak = 0.
    with mj.Renderer(r.m,424,638) as renderer:
        for k in range(-36,540):
            held = 0<=k<360
            r.target_turn = yaw if held else 0.
            r.step()
            peak=max(peak,abs(degrees(r.roll)))
            if k % 6:
                continue
            screen=Image.new('RGB',(1280,720),BG)
            draw=ImageDraw.Draw(screen)
            text(draw,28,40,f'0{index}    {label}',30,WHITE,True)
            text(draw,1250,40,'MuJoCo     /     PPO 180 Hz     /     PD 1800 Hz     /     1×',19,MUTED,False,'rm')
            for i,cam in enumerate(cams):
                x=642*i
                cam.lookat[:2]=origin if pivot else r.d.qpos[:2]
                renderer.update_scene(r.d, camera=cam, scene_option=opt)
                screen.paste(Image.fromarray(renderer.render()),(x,130))
                title = ('3D View', 'Top View')[i]
                text(draw,x+28,100,title,22,CYAN,True)
                text(draw,x+608,100,f'Peak Roll  {peak:.2f}°',21,CYAN,True,'rm')
                for pos,caption,value in [(28,'Yaw Rate',f'{r.yaw_rate:+.2f} rad/s'),
                                          (280,'Body Roll',f'{degrees(r.roll):+z.2f}°'),
                                          (465,'Body Pitch',f'{degrees(r.pitch):+z.2f}°')]:
                    text(draw,x+pos,586,caption,16,MUTED)
                    text(draw,x+pos,620,value,24,WHITE,True)
            draw.line((28,654,1252,654),'#3A5368',2)
            stage='Turning' if held else 'Released' if k>=360 else 'Ready'
            text(draw,28,685,stage,20,CYAN,True)
            text(draw,260,685,f'Speed Cmd  {speed:.1f} m/s        Yaw Cmd  {yaw if held else 0.:.1f} rad/s',19,MUTED)
            text(draw,1252,685,f'{(k+36)/180:.2f} / 3.20 s',18,MUTED,False,'rm')
            if index==2 and k==258:
                screen.save(ROOT/'ppo-pd-turn.png')
            writer.send(screen.tobytes())


if __name__=='__main__':
    stream=video.write_frames(str(ROOT/'ppo-pd-turn.mp4'),(1280,720),fps=30,codec='libx264',
                              pix_fmt_out='yuv420p',quality=8,macro_block_size=1,
                              output_params=['-movflags','+faststart'])
    stream.send(None)
    try:
        segment(stream,1,'Pivot Turn',0,1.5)
        segment(stream,2,'Drive Turn',1,1.5)
        segment(stream,3,'High-Speed Spin',0,9.)
    finally:
        stream.close()
