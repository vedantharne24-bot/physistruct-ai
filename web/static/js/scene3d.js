// Realistic 3D specimen renderer: PBR cut-away specimen, GPU volume ray-marching,
// glowing crack surfaces, holographic platform, bloom.
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { RoomEnvironment } from "three/addons/environments/RoomEnvironment.js";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { EffectComposer } from "three/addons/postprocessing/EffectComposer.js";
import { RenderPass } from "three/addons/postprocessing/RenderPass.js";
import { UnrealBloomPass } from "three/addons/postprocessing/UnrealBloomPass.js";
import { OutputPass } from "three/addons/postprocessing/OutputPass.js";
import { getBytes } from "./api.js";

const R = 0.9, H = 0.85;                 // specimen radius / half-height (data units)
const CRACK = new THREE.Color("#ff7a45");
const CYAN = new THREE.Color("#2ef2ff");

// ---------------------------------------------------------------- shaders
const CAP_VS = /* glsl */`
  uniform mat4 uLocal;
  varying vec3 vData;
  void main() {
    vData = (uLocal * vec4(position, 1.0)).xyz;
    gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
  }`;
const CAP_FS = /* glsl */`
  precision highp float;
  precision highp sampler3D;
  uniform sampler3D uMu;
  uniform sampler3D uCrack;
  uniform vec3 uCrackColor;
  uniform vec3 uCyan;
  uniform float uTime;
  varying vec3 vData;
  void main() {
    float r = length(vData.xy);
    if (r > ${R.toFixed(3)} || abs(vData.z) > ${H.toFixed(3)}) discard;
    vec3 tc = vData * 0.5 + 0.5;
    float mu = texture(uMu, tc).r * 1.6;
    float c = texture(uCrack, tc).r;
    vec3 col = mix(vec3(0.006, 0.008, 0.014), vec3(0.15, 0.18, 0.225), smoothstep(0.08, 1.05, mu));
    col += vec3(0.42, 0.40, 0.36) * smoothstep(1.2, 1.5, mu);           // dense inclusions
    float grain = fract(sin(dot(floor(vData.xy * 380.0), vec2(12.9898, 78.233))) * 43758.5453);
    col *= 0.94 + 0.06 * grain;                                          // polished-section grain
    col = mix(col, uCrackColor * 2.6, smoothstep(0.25, 0.75, c));        // cracks glow (bloom)
    float edge = smoothstep(${(R - 0.018).toFixed(3)}, ${R.toFixed(3)}, r) + smoothstep(${(H - 0.018).toFixed(3)}, ${H.toFixed(3)}, abs(vData.z));
    col += uCyan * edge * 0.9;
    vec2 g = abs(fract(vData.yz * 10.0) - 0.5);
    col += uCyan * 0.02 * (1.0 - smoothstep(0.0, 0.03, min(g.x, g.y)));
    gl_FragColor = vec4(col, 1.0);
  }`;

const VOL_VS = /* glsl */`
  varying vec3 vData;
  void main() {
    vData = position;
    gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
  }`;
const VOL_FS = /* glsl */`
  precision highp float;
  precision highp sampler3D;
  uniform sampler3D uMu;
  uniform sampler3D uCrack;
  uniform vec3 uCam;
  uniform vec4 uClip;          // (n, d): samples with dot(n, p) > d are cut away (if uUseClip)
  uniform float uUseClip;
  uniform float uMatrix;       // matrix haze strength
  uniform vec3 uCrackColor;
  varying vec3 vData;
  const int STEPS = 192;
  void main() {
    vec3 ro = uCam;
    vec3 rd = normalize(vData - uCam);
    vec3 inv = 1.0 / rd;
    vec3 t0 = (-1.0 - ro) * inv, t1 = (1.0 - ro) * inv;
    vec3 tmin = min(t0, t1), tmax = max(t0, t1);
    float tn = max(max(max(tmin.x, tmin.y), tmin.z), 0.0);
    float tf = min(min(tmax.x, tmax.y), tmax.z);
    if (tn >= tf) discard;
    float dt = 2.0 * 1.7320508 / float(STEPS);
    float t = tn + dt * fract(sin(dot(gl_FragCoord.xy, vec2(12.9898, 78.233))) * 43758.5453);
    vec4 acc = vec4(0.0);
    for (int i = 0; i < STEPS; i++) {
      if (t > tf || acc.a > 0.97) break;
      vec3 p = ro + rd * t;
      t += dt;
      if (uUseClip > 0.5 && dot(uClip.xyz, p) > uClip.w) continue;
      if (dot(p.xy, p.xy) > ${(R * R).toFixed(4)} || abs(p.z) > ${H.toFixed(3)}) continue;
      vec3 tc = p * 0.5 + 0.5;
      float c = texture(uCrack, tc).r;
      float mu = texture(uMu, tc).r * 1.6;
      vec4 s;
      if (c > 0.3) {
        // shade crack sheets as surfaces: normal = gradient of the crack field
        const float e = 1.5 / 128.0;
        vec3 gr = vec3(texture(uCrack, tc + vec3(e, 0, 0)).r - texture(uCrack, tc - vec3(e, 0, 0)).r,
                       texture(uCrack, tc + vec3(0, e, 0)).r - texture(uCrack, tc - vec3(0, e, 0)).r,
                       texture(uCrack, tc + vec3(0, 0, e)).r - texture(uCrack, tc - vec3(0, 0, e)).r);
        vec3 n = normalize(gr + vec3(1e-5));
        float lam = abs(dot(n, rd));
        float rimL = pow(1.0 - lam, 3.0);
        s = vec4(uCrackColor * (0.25 + 1.05 * lam) + vec3(1.0, 0.85, 0.6) * rimL * 0.6, 0.55 * c);
      } else if (mu < 0.35) {
        s = vec4(0.62, 0.52, 1.0, 0.2);
      } else if (mu > 1.25) {
        s = vec4(0.85, 0.9, 1.0, 0.14);
      } else {
        float shellF = smoothstep(${(R - 0.05).toFixed(3)}, ${R.toFixed(3)}, length(p.xy)) + smoothstep(${(H - 0.05).toFixed(3)}, ${H.toFixed(3)}, abs(p.z));
        s = vec4(0.2, 0.62, 0.95, (0.0015 + 0.05 * shellF) * uMatrix);
      }
      s.a = 1.0 - pow(1.0 - s.a, dt * 96.0);
      acc.rgb += (1.0 - acc.a) * s.a * s.rgb;
      acc.a += (1.0 - acc.a) * s.a;
    }
    if (acc.a < 0.002) discard;
    gl_FragColor = acc;                                  // premultiplied alpha
  }`;

// ---------------------------------------------------------------- helpers
function volumeTexture(data, n) {
  const tex = new THREE.Data3DTexture(data, n, n, n);
  tex.format = THREE.RedFormat;
  tex.type = THREE.UnsignedByteType;
  tex.minFilter = tex.magFilter = THREE.LinearFilter;
  tex.wrapS = tex.wrapT = tex.wrapR = THREE.ClampToEdgeWrapping;
  tex.unpackAlignment = 1;
  tex.needsUpdate = true;
  return tex;
}

function brushedTexture() {
  // fine concentric machining marks for the specimen's roughness map
  const c = document.createElement("canvas");
  c.width = 512; c.height = 64;
  const g = c.getContext("2d");
  const img = g.createImageData(512, 64);
  for (let y = 0; y < 64; y++) {
    const band = 0.5 + 0.5 * Math.sin(y * 1.7) * Math.sin(y * 0.37);
    for (let x = 0; x < 512; x++) {
      const v = 120 + 60 * band + 40 * (Math.random() - 0.5);
      const o = (y * 512 + x) * 4;
      img.data[o] = img.data[o + 1] = img.data[o + 2] = v; img.data[o + 3] = 255;
    }
  }
  g.putImageData(img, 0, 0);
  const t = new THREE.CanvasTexture(c);
  t.wrapS = t.wrapT = THREE.RepeatWrapping;
  t.repeat.set(2, 6);
  return t;
}

function glowMaterial(color, opacity = 1) {
  return new THREE.MeshBasicMaterial({
    color: color.clone().multiplyScalar(2.2), transparent: true, opacity, toneMapped: false,
    blending: THREE.AdditiveBlending, depthWrite: false, side: THREE.DoubleSide,
  });
}

// ---------------------------------------------------------------- scene
export class SpecimenScene {
  constructor(container, opts = {}) {
    this.opts = { hero: false, ...opts };
    this.container = container;
    this.state = { mode: "cut", axis: "x", pos: 0.0, auto: this.opts.hero, scanner: true };
    this.clock = new THREE.Clock();

    const renderer = this.renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: "high-performance" });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 0.9;
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    renderer.localClippingEnabled = true;
    container.appendChild(renderer.domElement);

    const scene = this.scene = new THREE.Scene();
    scene.background = new THREE.Color(0x02040a);
    scene.fog = new THREE.Fog(0x02040a, 7, 14);
    const pmrem = new THREE.PMREMGenerator(renderer);
    this.envTex = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
    scene.environment = this.envTex;
    scene.environmentIntensity = 0.32;
    pmrem.dispose();

    const cam = this.camera = new THREE.PerspectiveCamera(30, 1, 0.05, 60);
    cam.position.set(3.7, 2.1, 3.9);
    const ctl = this.controls = new OrbitControls(cam, renderer.domElement);
    ctl.enableDamping = true;
    ctl.dampingFactor = 0.07;
    ctl.minDistance = 2.2;
    ctl.maxDistance = 9;
    ctl.target.set(0, -0.05, 0);
    ctl.autoRotate = this.state.auto;
    ctl.autoRotateSpeed = 0.7;
    if (this.opts.hero) { ctl.enableZoom = false; ctl.enablePan = false; }

    scene.add(new THREE.HemisphereLight(0x8fbfff, 0x05060a, 0.18));
    const key = new THREE.DirectionalLight(0xe8f6ff, 1.5);
    key.position.set(4, 6, 3);
    scene.add(key);
    const rim = new THREE.DirectionalLight(0x8f7bff, 0.6);
    rim.position.set(-5, 2.5, -4);
    scene.add(rim);
    const under = new THREE.PointLight(0x2ef2ff, 2.5, 4, 2);
    under.position.set(0, -0.6, 0);
    scene.add(under);

    this.buildPlatform();

    // data coordinates: x, y horizontal, z = specimen axis -> world up
    const root = this.root = new THREE.Group();
    root.rotation.x = -Math.PI / 2;
    scene.add(root);
    root.updateMatrixWorld(true);

    this.clipData = new THREE.Plane(new THREE.Vector3(1, 0, 0), 0);   // data coords: n.p > d removed
    this.clipWorld = new THREE.Plane();

    const shellGeo = new THREE.CylinderGeometry(R, R, 2 * H, 192, 1, false).rotateX(Math.PI / 2);
    const rough = brushedTexture();
    this.shellMat = new THREE.MeshPhysicalMaterial({
      color: 0x505862, metalness: 0.85, roughness: 0.42, roughnessMap: rough,
      clearcoat: 0.5, clearcoatRoughness: 0.3, envMapIntensity: 0.9,
      side: THREE.DoubleSide, clippingPlanes: [this.clipWorld], clipShadows: true,
    });
    this.shell = new THREE.Mesh(shellGeo, this.shellMat);
    root.add(this.shell);

    const edges = new THREE.LineSegments(
      new THREE.EdgesGeometry(new THREE.CylinderGeometry(R * 1.002, R * 1.002, 2 * H, 64, 1).rotateX(Math.PI / 2), 30),
      new THREE.LineBasicMaterial({ color: CYAN, transparent: true, opacity: 0.35 }));
    this.edges = edges;
    root.add(edges);

    this.emptyTex = volumeTexture(new Uint8Array(8), 2);
    this.capMat = new THREE.ShaderMaterial({
      uniforms: {
        uMu: { value: this.emptyTex }, uCrack: { value: this.emptyTex }, uLocal: { value: new THREE.Matrix4() },
        uCrackColor: { value: CRACK }, uCyan: { value: CYAN }, uTime: { value: 0 },
      },
      vertexShader: CAP_VS, fragmentShader: CAP_FS, side: THREE.DoubleSide,
      polygonOffset: true, polygonOffsetFactor: -1, polygonOffsetUnits: -1,
    });
    this.cap = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), this.capMat);
    root.add(this.cap);

    this.volMat = new THREE.ShaderMaterial({
      uniforms: {
        uMu: { value: this.emptyTex }, uCrack: { value: this.emptyTex }, uCam: { value: new THREE.Vector3() },
        uClip: { value: new THREE.Vector4(1, 0, 0, 0) }, uUseClip: { value: 0 }, uMatrix: { value: 1 },
        uCrackColor: { value: CRACK },
      },
      vertexShader: VOL_VS, fragmentShader: VOL_FS, side: THREE.BackSide, transparent: true, depthWrite: false,
      premultipliedAlpha: true,
    });
    this.volume = new THREE.Mesh(new THREE.BoxGeometry(2, 2, 2), this.volMat);
    this.volume.renderOrder = 10;
    root.add(this.volume);

    this.crackGroup = new THREE.Group();
    root.add(this.crackGroup);

    // post-processing: bloom on emissive cracks, rings and cut edges
    this.composer = new EffectComposer(renderer);
    this.composer.addPass(new RenderPass(scene, cam));
    this.bloom = new UnrealBloomPass(new THREE.Vector2(512, 512), 0.55, 0.4, 0.9);
    this.composer.addPass(this.bloom);
    this.composer.addPass(new OutputPass());

    this.ro = new ResizeObserver(() => this.resize());
    this.ro.observe(container);
    this.resize();
    this.applyState();
    this.loop = this.loop.bind(this);
    this.raf = requestAnimationFrame(this.loop);
  }

  buildPlatform() {
    const y0 = -H - 0.04;
    const g = this.platform = new THREE.Group();
    const disc = new THREE.Mesh(new THREE.CircleGeometry(1.75, 128),
      new THREE.MeshStandardMaterial({ color: 0x060a14, metalness: 0.95, roughness: 0.28, envMapIntensity: 0.8 }));
    disc.rotation.x = -Math.PI / 2;
    disc.position.y = y0;
    g.add(disc);
    const ring = (r, w, op) => {
      const m = new THREE.Mesh(new THREE.RingGeometry(r, r + w, 160), glowMaterial(CYAN, op));
      m.rotation.x = -Math.PI / 2;
      m.position.y = y0 + 0.002;
      g.add(m);
      return m;
    };
    ring(1.02, 0.012, 0.9);
    ring(1.32, 0.004, 0.45);
    ring(1.62, 0.006, 0.6);
    // tick marks
    const pts = [];
    for (let i = 0; i < 72; i++) {
      const a = (i / 72) * Math.PI * 2, r0 = i % 6 === 0 ? 1.4 : 1.46, r1 = 1.55;
      pts.push(new THREE.Vector3(Math.cos(a) * r0, y0 + 0.003, Math.sin(a) * r0), new THREE.Vector3(Math.cos(a) * r1, y0 + 0.003, Math.sin(a) * r1));
    }
    const ticks = new THREE.LineSegments(new THREE.BufferGeometry().setFromPoints(pts),
      new THREE.LineBasicMaterial({ color: CYAN, transparent: true, opacity: 0.45 }));
    g.add(ticks);
    this.ticks = ticks;
    // scanning ring + plane that sweep the specimen
    this.scanRing = new THREE.Mesh(new THREE.TorusGeometry(R + 0.07, 0.006, 8, 180), glowMaterial(CYAN, 1));
    this.scanRing.rotation.x = Math.PI / 2;
    g.add(this.scanRing);
    this.scanPlane = new THREE.Mesh(new THREE.CircleGeometry(R + 0.07, 96), glowMaterial(CYAN, 0.018));
    this.scanPlane.rotation.x = -Math.PI / 2;
    g.add(this.scanPlane);
    this.scene.add(g);
  }

  resize() {
    const w = Math.max(1, this.container.clientWidth), h = Math.max(1, this.container.clientHeight);
    this.renderer.setSize(w, h, false);
    this.composer.setSize(w, h);
    this.bloom.setSize(w, h);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
  }

  // ------------------------------------------------------------ data
  async load(seed, method = "physistruct", views = 8) {
    const q = `seed=${seed}&method=${method}&views=${views}`;
    const [mu, crack] = await Promise.all([getBytes(`/api/volume3d?${q}&kind=mu`), getBytes(`/api/volume3d?${q}&kind=crack`)]);
    const n = Math.round(Math.cbrt(mu.data.length));
    this.vol = { mu: mu.data, crack: crack.data, n };
    for (const t of [this.muTex, this.crackTex]) t?.dispose();
    this.muTex = volumeTexture(mu.data, n);
    this.crackTex = volumeTexture(crack.data, n);
    this.capMat.uniforms.uMu.value = this.volMat.uniforms.uMu.value = this.muTex;
    this.capMat.uniforms.uCrack.value = this.volMat.uniforms.uCrack.value = this.crackTex;

    let meshInfo = { median: null, faces: 0 };
    this.clearCracks();
    try {
      const r = await fetch(`/api/mesh3d?${q}`);
      if (r.ok) {
        const buf = await r.arrayBuffer();
        meshInfo = { median: parseFloat(r.headers.get("X-Median-Error")), faces: parseInt(r.headers.get("X-Faces")) };
        const gltf = await new GLTFLoader().parseAsync(buf, "");
        gltf.scene.traverse((o) => {
          if (!o.isMesh) return;
          const mat = new THREE.MeshStandardMaterial({
            vertexColors: true, roughness: 0.35, metalness: 0.05, side: THREE.DoubleSide,
            clippingPlanes: [this.clipWorld],
          });
          mat.onBeforeCompile = (sh) => {
            sh.fragmentShader = sh.fragmentShader.replace("#include <emissivemap_fragment>",
              "#include <emissivemap_fragment>\n totalEmissiveRadiance += vColor.rgb * 1.35;");
          };
          const m = new THREE.Mesh(o.geometry, mat);
          this.crackGroup.add(m);
        });
      }
    } catch (e) { console.warn("mesh", e); }
    this.applyState();
    return meshInfo;
  }

  clearCracks() {
    for (const m of [...this.crackGroup.children]) {
      m.geometry.dispose(); m.material.dispose(); this.crackGroup.remove(m);
    }
  }

  /** 2D slice (uint8 mu + crack) through the current volume, orthogonal to `axis` at `pos`. */
  slice(axis = this.state.axis, pos = this.state.pos) {
    if (!this.vol) return null;
    const { mu, crack, n } = this.vol;
    const k = Math.min(n - 1, Math.max(0, Math.round(((pos + 1) / 2) * n - 0.5)));
    const out = new Uint8Array(n * n), oc = new Uint8Array(n * n);
    for (let a = 0; a < n; a++) {
      for (let b = 0; b < n; b++) {
        let idx;                                                  // layout [z][y][x]
        if (axis === "x") idx = (n - 1 - a) * n * n + b * n + k;  // rows: z (top = +z), cols: y
        else if (axis === "y") idx = (n - 1 - a) * n * n + k * n + b;
        else idx = k * n * n + (n - 1 - a) * n + b;               // rows: y, cols: x
        out[a * n + b] = mu[idx];
        oc[a * n + b] = crack[idx] > 127 ? 1 : 0;
      }
    }
    return { mu: out, crack: oc, n };
  }

  // ------------------------------------------------------------ state
  set(opts) { Object.assign(this.state, opts); this.applyState(); }

  applyState() {
    const { mode, axis, pos, auto } = this.state;
    this.controls.autoRotate = auto;
    const n = new THREE.Vector3(axis === "x" ? 1 : 0, axis === "y" ? 1 : 0, axis === "z" ? 1 : 0);
    this.clipData.set(n, -pos);                                   // three keeps n.p + c >= 0 ... flip below
    // keep the half with n.p < pos:  (-n).p + pos >= 0
    const keep = new THREE.Plane(n.clone().negate(), pos);
    this.root.updateMatrixWorld(true);
    this.clipWorld.copy(keep).applyMatrix4(this.root.matrixWorld);
    this.volMat.uniforms.uClip.value.set(n.x, n.y, n.z, pos);

    // cap: a plane through the cut, in data coordinates
    this.cap.position.set(0, 0, 0);
    this.cap.rotation.set(0, 0, 0);
    if (axis === "x") { this.cap.rotation.y = Math.PI / 2; this.cap.position.x = pos; }
    else if (axis === "y") { this.cap.rotation.x = -Math.PI / 2; this.cap.position.y = pos; }
    else { this.cap.position.z = pos; }
    this.cap.updateMatrix();
    this.capMat.uniforms.uLocal.value.copy(this.cap.matrix);

    const cut = mode === "cut", xray = mode === "xray", vol = mode === "volume";
    this.shell.visible = cut || xray;
    this.shellMat.transparent = xray;
    this.shellMat.opacity = xray ? 0.13 : 1;
    this.shellMat.depthWrite = !xray;
    this.shellMat.clippingPlanes = cut ? [this.clipWorld] : [];
    this.shellMat.needsUpdate = true;
    this.cap.visible = cut;
    this.volume.visible = xray || vol;
    this.volMat.uniforms.uUseClip.value = vol ? 1 : 0;
    this.volMat.uniforms.uMatrix.value = vol ? 1.0 : 0.5;
    this.bloom.strength = cut ? 0.55 : 0.32;
    this.crackGroup.visible = cut || xray;
    this.crackGroup.traverse((o) => {
      if (o.isMesh) { o.material.clippingPlanes = cut ? [this.clipWorld] : []; o.material.needsUpdate = true; }
    });
    this.edges.visible = !cut;
  }

  loop() {
    this.raf = requestAnimationFrame(this.loop);
    const t = this.clock.getElapsedTime();
    this.controls.update();
    if (this.opts.hero && this.state.animateCut !== false) {
      const p = 0.12 * Math.sin(t * 0.35);
      if (Math.abs(p - this.state.pos) > 0.002) { this.state.pos = p; this.applyState(); }
    }
    const sy = Math.sin(t * 0.9) * (H - 0.05);
    this.scanRing.position.y = sy;
    this.scanPlane.position.y = sy;
    this.scanRing.visible = this.scanPlane.visible = this.state.scanner;
    this.ticks.rotation.y = t * 0.08;
    const camData = this.root.worldToLocal(this.camera.position.clone());
    this.volMat.uniforms.uCam.value.copy(camData);
    this.capMat.uniforms.uTime.value = t;
    this.composer.render();
  }

  dispose() {
    cancelAnimationFrame(this.raf);
    this.ro.disconnect();
    this.controls.dispose();
    this.clearCracks();
    this.scene.traverse((o) => {
      o.geometry?.dispose?.();
      if (o.material) [].concat(o.material).forEach((m) => m.dispose());
    });
    for (const t of [this.muTex, this.crackTex, this.emptyTex, this.envTex]) t?.dispose();
    this.composer.dispose?.();
    this.renderer.dispose();
    this.renderer.domElement.remove();
  }
}
