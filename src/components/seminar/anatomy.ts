import { CatmullRomCurve3, TubeGeometry, Vector3, Group, Mesh, MeshStandardMaterial, SphereGeometry, PlaneGeometry, Matrix4, type SkinnedMesh, type Vector4 } from 'three'
import { RoundedBoxGeometry } from 'three/addons/geometries/RoundedBoxGeometry.js'

export function addFace(mesh: SkinnedMesh, student:boolean, expression:Vector4, source: MeshStandardMaterial) {
  const i=mesh.skeleton.bones.findIndex(b=>b.name==='head')
  const root=new Group()
  root.name='Facial anatomy'
  root.applyMatrix4(new Matrix4().multiplyMatrices(mesh.skeleton.boneInverses[i],mesh.bindMatrix))
  root.scale.multiplyScalar(.001)
  mesh.skeleton.bones[i].add(root)
  const parts:Mesh[]=[]
  function part(name:string,geometry:TubeGeometry|PlaneGeometry|SphereGeometry|RoundedBoxGeometry,color:number,roughness=.56){
    const material=new MeshStandardMaterial({color,roughness,envMap:source.envMap,envMapIntensity:.58,side:2})
    const obj=new Mesh(geometry,material)
    obj.name=name
    root.add(obj);parts.push(obj)
    return obj
  }
  const [cx,y,z,w,offset]=student?[4.1,1140,97,15,32.8]:[2.5,1133.5,41,14,30]
  for(const side of [-1,1]){
    const x=cx+side*offset
    const eye=part('Globe '+side,new SphereGeometry(1,64,40),0xffffff,.28)
    eye.scale.set(18,12,5)
    eye.position.set(x,y,z-6.25)
    eye.material.customProgramCacheKey=()=>"iris"+side+student
    eye.material.onBeforeCompile=s=>{
      s.uniforms.expression={value:expression}
      s.vertexShader='varying vec3 globe;\n'+s.vertexShader.replace('#include <begin_vertex>','#include <begin_vertex>\nglobe=position*vec3(18.,12.,5.);')
      s.fragmentShader='varying vec3 globe;uniform vec4 expression;\n'+s.fragmentShader.replace('#include <color_fragment>',`
        float t=globe.x*${side}.0/${w}.0;
        float h=max(0.,1.-t*t);
        float v=globe.y-.06*t*${w}.0;
        if(globe.z<0. || h<=0. || v<-${student?3.45:3.05}*pow(h,.77)-.2 || v>${student?4.85:4.25}*pow(h,.83)-1.04*t*h+.2) discard;
        vec2 d=globe.xy-expression.yz-vec2(${-side*.48},.68);
        float r=length(d);
        float a=atan(d.y,d.x);
        float grain=sin(71.*a+.9*r)+.55*sin(135.*a-r);
        vec3 brown=vec3(.131,.063,.033)*(.91+grain*.14-d.y*.062);
        brown*=1.-.74*smoothstep(4.55,5.75,r);
        vec3 iris=mix(vec3(.012,.008,.006),brown,smoothstep(2.28,2.78,r));
        float edge=smoothstep(5.,15.,abs(globe.x));
        vec3 sclera=mix(vec3(.51,.47,.43),vec3(.27,.128,.098),edge);
        diffuseColor.rgb=mix(iris,sclera,smoothstep(5.47,5.95,r))*(.98-.42*smoothstep(.3,4.,globe.y));
        vec2 shine=d-vec2(-1.9,1.65);
        totalEmissiveRadiance+=vec3(.65)*exp(-dot(shine,shine)/.42);
      `).replace('#include <opaque_fragment>',`
        outgoingLight=diffuseColor.rgb*.79+totalEmissiveRadiance+.23*totalSpecular;
        #include <opaque_fragment>
      `)
    }
    for(const upper of [true,false]){
      const g=new PlaneGeometry(1,1,48,6)
      const lid=part((upper?'Upper lid ':'Lower lid ')+side,g,upper?0xd69f91:0xe2afa0)
      const pos=g.attributes.position, closed=pos.clone()
      for(let j=0;j<pos.count;j++){
        const t=j%49/24-1,k=Math.floor(j/49)/6,h=Math.max(0,1-t*t)
        const lo=-(student?3.45:3.05)*h**.77
        const hi=(student?4.85:4.25)*h**.83-1.04*t*h
        for(const attr of [pos,closed]){
          const v=.06*w*t+(attr===closed?lo*.7:upper?hi:lo)+(upper?1:-1)*k*(upper?9:5)
          const depth=5*Math.sqrt(Math.max(.01,1-(w*t/18)**2-(v/12)**2))
          attr.setXYZ(j,x+side*w*t,y+v,z-6.25+depth+.58+.4*Math.sin(k*Math.PI)-k*k*.65)
        }
      }
      g.morphAttributes.position=[closed];g.computeVertexNormals();lid.updateMorphTargets()
      lid.onBeforeRender=()=>{lid.morphTargetInfluences![0]=expression.x}
      lid.material.customProgramCacheKey=()=>"lid"+upper+student
      lid.material.onBeforeCompile=s=>{
        s.fragmentShader=s.fragmentShader.replace('#include <color_fragment>',`
          #include <color_fragment>
          diffuseColor.rgb*=mix(vec3(${upper?'0.042,0.021,0.015':'0.61,0.39,0.34'}),vec3(1.),smoothstep(.025,${upper?'.16':'.12'},1.-vUv.y));
        `)
      }
      const shade=lid.material.onBeforeCompile
      lid.material.onBeforeCompile=(shader,renderer)=>{
        shade(shader,renderer)
        shader.vertexShader='varying vec2 eyelid;\n'+shader.vertexShader.replace('#include <project_vertex>','#include <project_vertex>\neyelid=vec2(2.*uv.x-1.,transformed.y-'+y.toFixed(1)+');')
        shader.fragmentShader='varying vec2 eyelid;\n'+shader.fragmentShader.replace('#include <color_fragment>',`
          float h=max(0.,1.-eyelid.x*eyelid.x);
          float v=eyelid.y-.06*eyelid.x*${w}.;
          if(v<-${student?3.45:3.05}*pow(h,.77)-.24 || v>${student?4.85:4.25}*pow(h,.83)-1.04*eyelid.x*h+.28) discard;
          #include <color_fragment>
        `).replace('#include <opaque_fragment>', `
          outgoingLight=diffuseColor.rgb*vec3(.79,.85,.93)*(.83+.17*vUv.y);
          #include <opaque_fragment>
        `)
      }
      lid.material.defines={USE_UV:''}
    }
  }
  // Tapered temple wisps follow the outer cheek, in head-local millimetres.
  for(const side of [-1,1]){
    for(let n=0;n<11;n++){
      const f=n/10, bend=Math.sin(14*n+side)
      const points=[
        [49+f*9,54,-30],[58+f*6,33,-19+4*bend],[62+f*5,13,-20+5*bend],
        [65+f*3+bend,-1,-24+6*bend],[61+f*4+bend*2,-10-f*18,-29-f*3+5*bend]
      ].map(([a,b,c])=>new Vector3(cx+side*a,y+b,z+c))
      const curve=new CatmullRomCurve3(points)
      const strand=new TubeGeometry(curve,18,.128,4,false)
      const attr=strand.attributes.position
      for(let j=0;j<attr.count;j++){
        const t=Math.floor(j/5)/18
        const point=new Vector3().fromBufferAttribute(attr,j).lerp(curve.getPointAt(t),t*t*.94)
        attr.setXYZ(j,point.x,point.y,point.z)
      }
      part('Temple wisp '+side+' '+n,strand,n%3?0x281e1b:0x47332a,.67)
    }
  }
  const [mx,my,mz]=student?[3,1080,100]:[2,1077,46]
  const cavity=part('Oral cavity',new SphereGeometry(1,40,24),0x45141b)
  cavity.scale.set(25,13,10);cavity.position.set(mx,my-3,mz-23)
  for(let n=-4;n<4;n++){
    const dx=(n+.5)*5.6
    const tooth=part('Upper tooth '+n,new RoundedBoxGeometry(5.57,7,3,3,.65),0x887567)
    tooth.position.set(mx+dx,my+2.3+.002*dx*dx,mz-6-.022*dx*dx)
    tooth.rotation.y=.044*dx
  }
  const tongue=part('Tongue',new SphereGeometry(1,32,16),0x61262b)
  tongue.scale.set(16,5,7);tongue.position.set(mx,my-7,mz-16)
  tongue.onBeforeRender=()=>{tongue.position.y=my-7-expression.w*3.1}
  source.addEventListener('dispose',()=>{
    root.removeFromParent()
    for(const p of parts){p.geometry.dispose();(p.material as MeshStandardMaterial).dispose()}
  })
}
