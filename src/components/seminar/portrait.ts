import { MathUtils, Vector4, type MeshStandardMaterial } from 'three'

// Each seat owns its expression, even when two seats use the same mesh.
export function portraitMaterial(source: MeshStandardMaterial, student: boolean, expression: Vector4) {
  const material = source.clone()
  material.customProgramCacheKey = () => source.customProgramCacheKey() + '-anatomy-' + student
  material.onBeforeCompile = (shader, renderer) => {
    source.onBeforeCompile(shader, renderer)
    shader.uniforms.expression = { value: expression }
    const declaration = 'uniform vec4 expression;\n'
    const center = student ? 'vec3(4.1,1140.0,32.8)' : 'vec3(2.5,1133.5,30.0)'
    const lip = student ? 'vec2(3.,1080.)' : 'vec2(2.,1077.)'
    const mask = student ? 'smoothstep(64.,82.,p.z)' : 'smoothstep(14.,27.,p.z)'
    shader.vertexShader = declaration + shader.vertexShader.replace('#include <begin_vertex>', `
      #include <begin_vertex>
      vec3 p = position*1000.;
      if (p.y>1010. && p.y<1175.) {
        float frontFace = ${mask};
        vec2 mouth = p.xy - ${lip};
        float jaw = (1.-smoothstep(12.,36.,abs(mouth.x))) *
                    (1.-smoothstep(-5.,4.,mouth.y)) * smoothstep(-65.,-26.,mouth.y);
        transformed.y -= .006*jaw*expression.w*frontFace;
      }
    `)
    shader.fragmentShader = declaration + shader.fragmentShader.replace('#include <roughnessmap_fragment>', `
      #include <roughnessmap_fragment>
      vec3 p = portraitPosition*1000.;
      if (p.y>1055. && p.y<1154. && p.z>0.) {
        float frontFace = ${mask};
        vec2 mouth = p.xy - ${lip};
        float opening = expression.w * (1.-smoothstep(2.,21.,abs(mouth.x)));
        float line = mouth.y - .0027*mouth.x*mouth.x + .35;
        if(frontFace>.9 && opening>.01 && abs(line)<3.9*opening) discard;
        vec3 mid = ${center};
        float side = sign(p.x-mid.x);
        float u = abs(p.x-mid.x)-mid.z;
        float v = p.y-mid.y-.06*u;
        float t = u / ${student ? '15.' : '14.'};
        float h = max(0.,1.-t*t);
        if (h>0. && abs(v)<8.) {
          float hi = ${student ? '4.85' : '4.25'}*pow(h,.83)-1.04*t*h;
          float lo = -${student ? '3.45' : '3.05'}*pow(h,.77);
          float closed = lo*.70;
          float top = mix(hi,closed,expression.x);
          float bottom = mix(lo,closed,expression.x);
          float eyeMask = smoothstep(0.,.16,h)*frontFace;
          if(frontFace>.95 && v>lo-.12 && v<hi+.12) discard;
          float band=smoothstep(lo-1.45,lo-.2,v)*(1.-smoothstep(hi+.4,hi+1.8,v));
          diffuseColor.rgb=mix(diffuseColor.rgb,vec3(.49,.26,.19),band*eyeMask*.87);
        }
      }
      if(p.y>1020.){
        vec3 cell=floor(p*2.8);
        float pore=fract(sin(dot(cell,vec3(13.1,71.3,23.7)))*4135.7)-.5;
        float detail=1.-smoothstep(.35,1.6,length(fwidth(p)));
        diffuseColor.rgb*=1.+skin*detail*(.064*pore+.013*sin(.93*p.x+.66*p.y));
        roughnessFactor=clamp(roughnessFactor+skin*detail*(.03+.09*pore),.19,1.);
        float lock=p.x+.18*p.y+1.6*sin(.046*p.y+.055*p.x);
        float fibers=.12*sin(lock*8.)+.09*sin(lock*4.2+.4*sin(p.y*.14));
        float darkHair=(1.-smoothstep(.038,.13,base.r))*smoothstep(1146.,1170.,p.y);
        diffuseColor.rgb*=1.+fibers*darkHair*detail;
      }
    `)
  }
  return material
}

export function animatePortrait(face: Vector4, time: number, age: number, yawError: number,
  writing: boolean, speaking: boolean, text: string, dt: number, reduced: boolean) {
  if (reduced) { face.set(0,0,0,0); return }
  const blinkTime = (time + .35*Math.sin(time*.48)) % 13.9
  const b = blinkTime < 5 ? blinkTime-2.8 : blinkTime < 9 ? blinkTime-6.4 : blinkTime-11.8
  face.x = MathUtils.smoothstep(b,0,.085)*(1-MathUtils.smoothstep(b,.12,.265))
  face.y = MathUtils.damp(face.y,MathUtils.clamp(yawError*10,-3,3)+.36*Math.tanh(6*Math.sin(time*1.74)),28,dt)
  face.z = MathUtils.damp(face.z,writing ? -2.2 : .29*Math.sin(time*2.1),18,dt)
  const beat = age*4.25
  const char = text[Math.floor(beat)]
  const vocal = speaking && (text ? char && !/[，。！？、；：,.!?\s]/.test(char) : age<4)
  const strength = char ? .54+(char.charCodeAt(0)%9)*.05 : .65
  face.w = MathUtils.damp(face.w,vocal ? strength*Math.sin(Math.PI*(beat%1))**2 : 0,24,dt)
}
