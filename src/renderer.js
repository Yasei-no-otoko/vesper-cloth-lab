// Two raster passes, one resolve. Camera depth supplies contact darkening.
// Direct illumination comes from a filtered orthographic shadow map.
function ranges(data) {
  const uints = x => new Uint32Array(x.buffer,x.byteOffset,x.byteLength/4);
  const nodes = uints(data.surfaceNodes), indices = uints(data.surfaceIndices);
  const parts = [];
  for (let first=0;first<indices.length;first+=3) {
    const shirt = nodes[indices[first]*12+8]>=data.boxerVertices;
    const prev = parts.at(-1);
    if (!prev || shirt!==prev.shirt) parts.push({shirt,first,count:3});
    else prev.count+=3;
  }
  return parts;
}

async function loadShaders(device,names) {
  const chunks = await Promise.all(names.map(async name=>{
    const response = await fetch(new URL('./'+name+'.wgsl',import.meta.url));
    if (!response.ok) throw Error('Cannot load '+name+' material.');
    return response.text();
  }));
  return device.createShaderModule({label:'VESPER '+names.join(' '), code:chunks.join('\n')});
}

export async function createRenderer(device,context,compact) {
  const format = navigator.gpu.getPreferredCanvasFormat();
  context.configure({device,format,alphaMode:'opaque',
    usage:GPUTextureUsage.RENDER_ATTACHMENT|GPUTextureUsage.COPY_SRC});
  const [shader,filter] = await Promise.all([loadShaders(device,['textiles','studio']),
                                           loadShaders(device,['resolve'])]);
  const {VERTEX,FRAGMENT} = GPUShaderStage;
  const bindLayout = entries => device.createBindGroupLayout({entries});
  const frameLayout = bindLayout([{binding:0,visibility:VERTEX|FRAGMENT,buffer:{type:'uniform'}}]);
  const meshLayout = bindLayout([0,1,2].map(binding=>({
    binding,visibility:VERTEX,buffer:{type:'read-only-storage'}
  })));
  const shadowLayout = bindLayout([
    {binding:0,visibility:FRAGMENT,texture:{sampleType:'depth'}},
    {binding:1,visibility:FRAGMENT,sampler:{type:'comparison'}}
  ]);
  const layout = device.createPipelineLayout({bindGroupLayouts:[frameLayout,meshLayout,shadowLayout]});
  const lightLayout = device.createPipelineLayout({bindGroupLayouts:[frameLayout,meshLayout]});
  const scene = device.createBuffer({
    label:'Studio camera',size:320,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.UNIFORM
  });
  const group = (layout,items)=>device.createBindGroup({layout,
    entries:items.map((resource,binding)=>({binding,resource}))});
  const cameraGroup = group(frameLayout,[{buffer:scene}]);
  const bodyFormat = 'rgba8unorm-srgb';
  const depth = {depthWriteEnabled:true,depthCompare:'less',format:'depth32float'};
  const sheet = device.createRenderPipelineAsync({
    label:'Softbox depth',layout:lightLayout,vertex:{module:shader,entryPoint:'shadowVertex'},
    depthStencil:{...depth,depthBias:2,depthBiasSlopeScale:1.42},
  });
  const resolve = device.createRenderPipelineAsync({
    label:'Studio tonality',layout:'auto',
    vertex:{module:filter,entryPoint:'triangle'},
    fragment:{module:filter,entryPoint:'finish',targets:[{format}]}
  });
  const materials = ['shadeBody','shadeLower','shadeUpper','shadeRods'].map(entryPoint=>
    device.createRenderPipelineAsync({
      label:'VESPER '+entryPoint,layout,
      vertex:{module:shader,entryPoint:'projectVertex'},
      fragment:{module:shader,entryPoint,targets:[{format:bodyFormat}]},
      depthStencil:depth
    }));
  const [sun,finish,...shades] = await Promise.all([sheet,resolve,...materials]);
  const usage = GPUTextureUsage.RENDER_ATTACHMENT|GPUTextureUsage.TEXTURE_BINDING;
  const makeTexture = (label,format,size)=>device.createTexture({label,format,size,usage});
  const mapSize = compact?1536:2304;
  const sunDepth = makeTexture('Softbox map',depth.format,[mapSize,mapSize]);
  const shadowView = sunDepth.createView();
  const linear = device.createSampler({minFilter:'linear',magFilter:'linear'});
  const comparison = device.createSampler({minFilter:'linear',magFilter:'linear',compare:'less-equal'});
  const lighting = group(shadowLayout,[shadowView,comparison]);
  const colorAttachment = view=>({view,loadOp:'clear',storeOp:'store',clearValue:[0,0,0,0]});
  const depthAttachment = view=>({view,depthLoadOp:'clear',depthStoreOp:'store',depthClearValue:1});
  const shadowPass = {label:'Softbox',colorAttachments:[],depthStencilAttachment:depthAttachment(shadowView)};
  let litPass, image, z, finishGroup, pieces;
  function resize(width,height) {
    if (image && image.width===width && image.height===height) return;
    image?.destroy();
    z?.destroy();
    const size = [width,height];
    image = makeTexture('Fabric and mannequin',bodyFormat,size);
    z = makeTexture('Camera depth',depth.format,size);
    const colorView=image.createView(), depthView=z.createView();
    litPass = {label:'Fitting room',colorAttachments:[colorAttachment(colorView)],
               depthStencilAttachment:depthAttachment(depthView)};
    finishGroup=group(finish.getBindGroupLayout(0),[{buffer:scene},colorView,depthView,linear]);
  }
  function attach(data,{form,cloth,rack}) {
    const attr = cloth.attribute;
    const prepare = mesh => ({
      ...mesh,bind:group(meshLayout,[mesh.position,mesh.normal,mesh.attribute||attr].map(buffer=>({buffer})))
    });
    const body=prepare(form), fabric=prepare(cloth), bar=prepare(rack);
    if (bar.count!==49392) throw Error('Unexpected hanger mesh.');
    pieces=[
      [body,0,0,body.count,0],
      ...ranges(data).map(r=>[fabric,r.shirt?2:1,1,r.count,r.first]),
      [bar,3,2,11760,0],
      [bar,3,3,11760,11760],
      [bar,3,4,11760,11760],
      [bar,3,5,25872,23520]
    ];
  }
  function draw(pass,light,s) {
    pass.setBindGroup(0,cameraGroup);
    if (light) pass.setPipeline(sun);
    else pass.setBindGroup(2,lighting);
    let current=null, material=-1;
    for (const [mesh,style,id,count,first] of pieces) {
      if (id>1 && (id!==5?s.travel:s.shirtTravel)<=.805) continue;
      if (!light && style!==material) {pass.setPipeline(shades[style]);material=style;}
      if (mesh!==current) {
        pass.setBindGroup(1,mesh.bind);
        pass.setIndexBuffer(mesh.index,'uint32');
        current=mesh;
      }
      pass.drawIndexed(count,1,first,0,id);
    }
    pass.end();
  }
  function render(encoder,projection,state) {
    device.queue.writeBuffer(scene,0,projection);
    draw(encoder.beginRenderPass(shadowPass),true,state);
    draw(encoder.beginRenderPass(litPass),false,state);
    const output=context.getCurrentTexture();
    const pass=encoder.beginRenderPass({
      label:'Resolve',colorAttachments:[colorAttachment(output.createView())]
    });
    pass.setPipeline(finish);
    pass.setBindGroup(0,finishGroup);
    pass.draw(3);
    pass.end();
    return output;
  }
  return {attach,resize,render,format};
}
