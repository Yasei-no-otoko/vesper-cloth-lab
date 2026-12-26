import {clamp,unit} from './camera.js';

function normalized(v) {
  if (!Array.isArray(v) && !ArrayBuffer.isView(v)) throw TypeError('Expected a three-vector');
  if (v.length !== 3 || !v.every(n=>Number.isFinite(n) && Math.abs(n)<1000)) throw RangeError('Invalid point');
  return Array.from(v);
}

// A readback is made only on contact. Match it to the controller pose and
// pointer ray from the very same frame, even if mapAsync finishes much later.
export function installInput({canvas,device,rig,solver,camera,action,state,last,onGrip,onFailure}) {
  let ticket=0, anchor=null, mode='idle';
  const pointers=new Map();
  const abort = new AbortController();
  const signal = abort.signal;
  function release() {
    ++ticket;
    mode='idle';
    anchor=null;
    camera.held=false;
    rig.release();
  }
  async function grabRay(origin,dir) {
    release();
    const request=ticket;
    const step=last().slice();
    const buffer = device.createBuffer({label:'Fabric pick',size:solver.x.size,
      usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ});
    try {
      const enc=device.createCommandEncoder();
      enc.copyBufferToBuffer(solver.x,0,buffer,0,solver.x.size);
      device.queue.submit([enc.finish()]);
      await buffer.mapAsync(GPUMapMode.READ);
      if (ticket!==request || signal.aborted) return false;
      const hit=rig.pick(new Float32Array(buffer.getMappedRange()),origin,dir,step);
      if (!hit) return false;
      anchor=hit.world;
      rig.grasp(hit.rest,hit.world,hit.shirt);
      camera.held=true;
      return true;
    } finally {buffer.destroy();}
  }
  function pullWorld(world) {
    if (!anchor || !rig.state().dragging) return false;
    rig.pull(world);
    if (!rig.state().dragging) {release(); onGrip();}
    return true;
  }
  function drag(x,y) {
    return !!anchor && Number.isFinite(x+y) && pullWorld(camera.onPlane(x,y,anchor));
  }
  function locate(e) {
    const r=canvas.getBoundingClientRect();
    return [(e.clientX-r.left)/r.width,(e.clientY-r.top)/r.height];
  }
  function turn(from,to) { camera.turn(to[0]-from[0],to[1]-from[1]); }
  function gap(a,b) {return Math.max(2,Math.hypot((a[0]-b[0])*canvas.clientWidth,(a[1]-b[1])*canvas.clientHeight));}
  async function start(e) {
    if (e.button!==0 && e.button!==2) return;
    e.preventDefault();
    canvas.setPointerCapture(e.pointerId);
    const point=locate(e);
    pointers.set(e.pointerId,point);
    if (pointers.size>1) {release();mode='pinch';return;}
    if (e.button===2) {release();mode='orbit';return;}
    const waiting=grabRay(camera.eye,camera.ray(...point));
    mode='picking';
    const active=ticket;
    const hit=await waiting;
    const latest=pointers.get(e.pointerId);
    if (active!==ticket || !latest || pointers.size!==1) return;
    mode=hit?'pull':'orbit';
    if (hit) drag(...latest);
    else turn(point,latest);
  }
  canvas.addEventListener('pointerdown',e=>start(e).catch(onFailure),{signal});
  canvas.addEventListener('pointermove',e=>{
    const prev=pointers.get(e.pointerId);
    if (!prev) return;
    const next=locate(e);
    pointers.set(e.pointerId,next);
    if (pointers.size===2) {
      const other=Array.from(pointers.values()).find(p=>p!==next);
      camera.dolly(gap(prev,other)/gap(next,other));
      camera.turn((next[0]-prev[0])*.5,(next[1]-prev[1])*.5);
    } else if (mode==='pull') drag(...next);
    else if (mode==='orbit') turn(prev,next);
  },{signal});
  function stop(e) {
    if (!pointers.delete(e.pointerId)) return;
    release();
    if (pointers.size===1) mode='orbit';
  }
  for (const name of ['pointerup','pointercancel','lostpointercapture']) canvas.addEventListener(name,stop,{signal});
  canvas.addEventListener('contextmenu',e=>e.preventDefault(),{signal});
  canvas.addEventListener('wheel',e=>{
    e.preventDefault();
    const unit = e.deltaMode===1?16:e.deltaMode===2?canvas.clientHeight:1;
    if (!camera.held) camera.dolly(Math.exp(clamp(e.deltaY*unit*.0012,-.5,.5)));
  },{passive:false,signal});
  window.addEventListener('blur',()=>{pointers.clear();release();},{signal});
  // Space activates a keyboard-focused button. After a mouse/touch selection
  // it is the garment shortcut, even if Chromium now matches :focus-visible.
  let pointerButton=null;
  window.addEventListener('pointerdown',e=>{
    pointerButton=e.target.closest?.('button') || null;
  },{capture:true,signal});
  window.addEventListener('focusout',e=>{
    if (pointerButton===e.target) pointerButton=null;
  },{signal});
  window.addEventListener('keydown',e=>{
    if (e.ctrlKey||e.metaKey||e.altKey||e.defaultPrevented) return;
    if (e.target?.isContentEditable||e.target?.matches?.('textarea, input:not([type=range])')) return;
    if (e.key==='Tab') pointerButton=null;
    if (e.target?.matches?.('button') && e.target!==pointerButton && e.code==='Space') return;
    if (e.target?.matches?.('input[type=range]') && /^(Arrow|Home|End)/.test(e.key)) return;
    if (e.repeat && !e.key.startsWith('Arrow')) return;
    const s=state();
    const commands={
      '1':['shirt',false],'2':['shirt',true],' ':['toggle'],t:['cycle'],w:['wind',!s.wind],
      s:['stress',!s.stress],m:['motion',!s.motion],c:['style',((s.shirt?s.shirtStyle:s.style)+1)%3],
      f:['full',!s.full],h:['hidden',!s.hidden],r:['reset'],home:['travel',0],end:['travel',1],
      arrowleft:['travel',(s.shirt?s.shirtTarget:s.target)-.05],
      arrowright:['travel',(s.shirt?s.shirtTarget:s.target)+.05]
    };
    const pair=commands[e.key.toLowerCase()];
    if (pair) {e.preventDefault();action(...pair);}
    else if (e.key==='Escape') {release(); if(s.hidden)action('hidden',false);}
  },{signal});
  return {
    release,drag,
    grab:(x,y)=>Number.isFinite(x+y) && x>=0 && x<=1 && y>=0 && y<=1 ?
      grabRay(camera.eye,camera.ray(x,y)) : Promise.resolve(false),
    ray(origin,direction) {
      const d=normalized(direction);
      if (Math.hypot(...d)<1e-6) throw RangeError('Expected a nonzero direction.');
      return grabRay(normalized(origin),unit(d));
    },
    pull(dx,dy,dz) {
      if (!anchor) return false;
      const delta=normalized([dx,dy,dz]);
      return pullWorld(anchor.map((v,i)=>v+delta[i]));
    },
    dispose() {abort.abort();pointers.clear();release();}
  };
}
