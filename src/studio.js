import {unpack} from './unpack.js';
import {createSolver} from './solver.js';
import {bakeField,createGeometry} from './geometry.js';
import {createRig} from './rig.js';
import {createRenderer} from './renderer.js';
import {Camera,clamp} from './camera.js';
import {installInput} from './controls.js';

export async function loadPattern() {
  const response=await fetch(new URL('../assets/atelier.vcz',import.meta.url));
  if (!response.ok) throw Error('Could not load both garments.');
  const bytes=await unpack(response);
  const length=new DataView(bytes).getUint32(0,true);
  const sections=JSON.parse(new TextDecoder().decode(new Uint8Array(bytes,4,length)));
  const data={boxerVertices:6671};
  for (const [name,[offset,count]] of Object.entries(sections)) data[name]=new Uint8Array(bytes,offset,count);
  if (data.seed.length!==14760*16 || data.nodes.length!==14760*48 || data.surfaceNodes.length!==62129*48)
    throw Error('The garment file does not match this solver.');
  return data;
}

const portraitQuery='(max-aspect-ratio: 11/10), (max-width: 820px) and (min-height: 560px)';
function framing(w,h,hidden) {
  if (hidden) return {cx:.5,cy:.5,usableWidth:.97,usableHeight:.98};
  if (matchMedia(portraitQuery).matches) {
    const panel=document.getElementById('deck');
    const expanded=panel?.parentElement?.closest('.expanded');
    const top=Math.min(.19*h,106);
    const bottom=clamp((panel?.offsetHeight||177)+10, Math.min(.365*h,190), h*(expanded ? .55 : .40));
    return {cx:.5,cy:(h+top-bottom)*.5/h,usableWidth:.945,usableHeight:(h-top-bottom)/h};
  }
  const left=h<=559?236:clamp(.21*w,248,352)+clamp(.035*w,22,68);
  const right=h<=559?160:clamp(.16*w,188,262)+clamp(.035*w,22,68);
  const cx=Math.max(.55,Math.min(.66,.5+(left-right*.67)/(2*w)));
  return {cx,cy:.50,usableWidth:clamp(2*(cx-left/w-.012),.38,.72),usableHeight:.965};
}

export async function initStudio({canvas,ui,device,onFailure}) {
  const context=canvas.getContext('webgpu');
  if (!context) throw Error('Cannot create the WebGPU canvas.');
  ui.loading('Preparing the garments…');
  const compact=matchMedia('(pointer: coarse)').matches;
  const dataPromise=loadPattern();
  const geometryPromise=Promise.all([dataPromise,bakeField(device)]).then(async ([data,field])=>{
    ui.loading('Setting up fabric contact…');
    const solver=await createSolver(device,data,field);
    return {geometry:await createGeometry(device,data,solver),solver};
  });
  const [data,rig,renderer,{geometry,solver}]=await Promise.all([
    dataPromise,dataPromise.then(createRig),createRenderer(device,context,compact),geometryPromise
  ]);
  renderer.attach(data,geometry);
  const camera=new Camera();
  let input, frame=0, fps=0, requestReset=true, playing=false, paused=null;
  let alive=true, scheduled=0, prior=0, lastCount=0, counted=0, pending=0, debt=0;
  let width=0,height=0,layout, quality=1, good=0, slow=0, dropped=0;
  let surfaceWidth=0,surfaceHeight=0,dirty=true;
  let view={stress:false,style:0,shirtStyle:2,hidden:false,full:false};
  const pose=new Float32Array(84);
  const last=()=>pose;
  function state() {
    const control=rig.state();
    if (playing && !control.cycling && control.shirtTravel===0 && control.shirtTarget===0) playing=false;
    return {...control,...view,mode:'WebGPU',frame,fps,cycling:playing,
      vertices:14760,boxerVertices:6671,shirtVertices:8089,simulationHz:180,dropped,quality};
  }
  function recordReset() {
    input?.release();
    camera.reset();
    rig.reset();
    requestReset=true;
    playing=false;
    paused=null;
    debt=dropped=0;
    view={stress:false,style:0,shirtStyle:2,hidden:false,full:false};
    dirty=true;
  }
  function action(name,value) {
    if (!alive) return false;
    const before=rig.state();
    const stop=()=>{input?.release();camera.overview=false;};
    switch (name) {
      case 'reset': recordReset();break;
      case 'full': case 'stress': case 'hidden': view[name]=!!value;dirty=true;break;
      case 'style':
        if (!Number.isInteger(value)||value<0||value>2) return false;
        view[before.shirt?'shirtStyle':'style']=value;break;
      case 'motion': case 'wind': rig.command(name,!!value);break;
      case 'shirt': stop();rig.command('shirt',!!value);break;
      case 'travel': case 'toggle':
        if (name==='travel' && !Number.isFinite(value)) return false;
        stop();
        if (before.shirt) {playing=false;paused=null;}
        rig.command(name,name==='travel'?clamp(value,0,1):undefined);break;
      case 'cycle':
        stop();rig.command('shirt',true);
        if (playing) {
          paused=before.shirtTarget;
          rig.command('travel',before.shirtTravel);
          playing=false;
        } else {
          if (paused===0) rig.command('travel',0);
          else rig.command('cycle');
          playing=true;paused=null;
        }
        break;
      default: return false;
    }
    ui.update(state());
    return true;
  }

  const resizeObserver=new ResizeObserver(()=>{dirty=true;});
  resizeObserver.observe(canvas);
  const deck=document.getElementById('deck');
  if (deck) resizeObserver.observe(deck);
  function resize() {
    const w=Math.max(1,canvas.clientWidth), h=Math.max(1,canvas.clientHeight);
    const factor=Math.min(devicePixelRatio||1,compact?2:2.5,Math.sqrt((compact?1.6e6:3.7e6)/(w*h)),
      device.limits.maxTextureDimension2D/Math.max(w,h))*quality;
    width=Math.max(1,Math.round(w*factor));height=Math.max(1,Math.round(h*factor));
    if (width!==canvas.width || height!==canvas.height) {canvas.width=width;canvas.height=height;}
    const sample=Math.min(compact?1.12:1.5,Math.max(1,Math.sqrt(4.2e6/(width*height))),
                          device.limits.maxTextureDimension2D/Math.max(width,height));
    surfaceWidth=Math.max(1,Math.round(width*sample));
    surfaceHeight=Math.max(1,Math.round(height*sample));
    renderer.resize(surfaceWidth,surfaceHeight);
    layout=framing(w,h,view.hidden);
    dirty=false;
  }
  function simulate(encoder,count) {
    if (requestReset && !count) count=1;
    if (count) {
      const steps=rig.tick(count);
      pose.set(steps.subarray((count-1)*84,count*84));
      solver.advance(encoder,steps,count,requestReset);
      geometry.update(encoder,pose);
      requestReset=false;
    }
  }
  function step(count) {
    const encoder=device.createCommandEncoder({label:'Advance cloth'});
    simulate(encoder,count);
    device.queue.submit([encoder.finish()]);
  }
  function draw(count,dt,readback) {
    if (dirty) resize();
    const encoder=device.createCommandEncoder({label:'VESPER frame'});
    simulate(encoder,count);
    const current=state();
    const scene=camera.project(current,pose,dt,width,height,layout);
    const output=renderer.render(encoder,scene,current);
    if (readback) readback(encoder,output);
    device.queue.submit([encoder.finish()]);
    ++frame;
    ui.update(current);
  }
  function rate(now) {
    if (!lastCount) {counted=frame;lastCount=now;return;}
    const elapsed=now-lastCount;
    if (elapsed<580) return;
    fps=(frame-counted)*1000/elapsed;
    counted=frame;lastCount=now;
    slow=fps<37?slow+1:0;
    good=fps>55?good+1:0;
    if (slow>=2 && quality>.61) {
      quality=Math.max(.60,quality*.85);dirty=true;slow=0;
    } else if (good>=8 && quality<1) {
      quality=Math.min(1,quality*1.065);dirty=true;good=0;
    }
  }
  function animate(now) {
    if (!alive) return;
    scheduled=requestAnimationFrame(animate);
    if (document.hidden||pending>=2) return;
    const delta=prior?Math.max(0,(now-prior)/1000):1/60;
    prior=now;
    debt+=delta*180;
    // Round exactly once. A 50 ms browser interval can be represented as
    // 8.999999999 steps, including after a resize or a requestAnimationFrame stall.
    const due=Math.floor(debt+1e-6);
    const count=Math.min(8,due);
    dropped+=due-count;
    debt=Math.max(0,debt-due);
    if (count===0 && !dirty && !requestReset) return;
    try {
      draw(count,delta);
      pending++;
      device.queue.onSubmittedWorkDone().then(()=>{--pending;},onFailure);
      rate(now);
    } catch(error) {onFailure(error);}
  }
  function visibility() {
    prior=lastCount=0;debt=0;
    if (document.hidden) input.release();
    else dirty=true;
  }
  document.addEventListener('visibilitychange',visibility);
  input=installInput({canvas,device,rig,solver,camera,action,state,last,
    onGrip:()=>{camera.overview=false;playing=false;paused=null;},onFailure});
  function dispose() {
    if (!alive) return;
    alive=false;
    cancelAnimationFrame(scheduled);
    input.dispose();
    document.removeEventListener('visibilitychange',visibility);
    resizeObserver.disconnect();
    context.unconfigure();
    device.destroy();
  }
  ui.loading('Draping the fabric…');
  step(1);
  for (let i=0;i<6;i++) step(4);
  draw(3,1/60);
  await device.queue.onSubmittedWorkDone();
  ui.ready();
  const controls=Object.freeze({
    status:state,command:action,grab:input.grab,drag:input.drag,
    ray:input.ray,pull:input.pull,release:input.release
  });
  return {controls,dispose,launch(){if (alive && !scheduled) scheduled=requestAnimationFrame(animate);},
          device,geometry,rig,solver,renderer,camera,action,step,draw,last,
          reset(){recordReset();step(1);}};
}
