/* Continuous M3 display. One decoded RGB-video clock drives every scene update.
   While the video plays, the stabilised view is drawn at display rate between the
   two data frames around the video clock; paused, stepped or in the per-frame
   view it shows whole frames only. */
"use strict";
const el = id => document.getElementById(id), vid = el("video"), pitch = el("pitch"), V = (x = 0, y = 0, z = 0) => new THREE.Vector3(x, y, z);
const modes = { "native-camera": "native pass", "subset-recovery": "subset recovery", rejected: "refused, pitch left empty", skipped: "calibration borrowed from neighbours" };
const tiers = { skeleton: "capsule figure", heading: "heading only", position: "position only" };
const roles = { left: "Team A", right: "Team B", official: "referee", "keeper-left": "left keeper", "keeper-right": "right keeper", unknown: "unassigned" };
const neutral = { official: 0x1c1d21, "keeper-left": 0xf08a24, "keeper-right": 0xf08a24, unknown: 0xd8cfb8 };
let data = null, stats = null, index = 0, track = null, smooth = true, version = 0, frameCallback = null;
let kitColors = true, trails = false, carriedOn = false, palette = {};
let priorOn = false, courseOn = false;
// phase: the (fractional) data frame last drawn. anchor: media time and wall time
// of the video frame on screen. live: the running display clock. kinds and stand
// record what was drawn for each track (form, ground position).
let phase = 0, anchor = null, live = null;
const kinds = new Map(), stand = new Map();
// Display-only enlargement of figures in wide views, about each person's ground
// point: positions on the pitch are untouched. `pivot` is set while one is drawn.
let mag = 1, pivot = null, veiled = false;
let overviewCenter = V(), overviewSize = [105, 68];
let az = .03, elevation = .74, zoom = 1, topView = false, drag = null;
// Colour looks of the page and the 3D pitch; ?look=clean|broadcast|site picks one.
const LOOKS = {
    clean: { sky: 0xeef1ee, apron: 0xe2e7e2, ground: 0x9fb5a5, stripes: ["#6dac7b", "#77b584"], chalk: "#ffffff", veil: [1, 1, 1], veilMix: .55 },
    broadcast: { sky: 0xf1f2f1, apron: 0xdfe3df, ground: 0x6f8f77, stripes: ["#2f8a48", "#38964f"], chalk: "#ffffff", veil: [.04, .1, .06], veilMix: .5 },
    site: { sky: 0xe9eef5, apron: 0xdce3ed, ground: 0x8aa0b5, stripes: ["#4f9b82", "#58a48b"], chalk: "#f4fbf8", veil: [.055, .09, .15], veilMix: .45 },
};
const lookName = LOOKS[new URLSearchParams(location.search).get("look")] ? new URLSearchParams(location.search).get("look") : (document.documentElement.dataset.look || "broadcast");
const LOOK = LOOKS[lookName] || LOOKS.broadcast;
document.documentElement.dataset.look = lookName;
function createRenderer() {
    try {
        return new THREE.WebGLRenderer({canvas:pitch, antialias:true, preserveDrawingBuffer:true});
    } catch (error) {
        const main = document.querySelector("main");
        const heading = document.createElement("h1");
        heading.textContent = "Match replay";
        const note = document.createElement("p");
        note.textContent = "This browser cannot start WebGL. Play the exported side-by-side video instead.";
        const links = document.createElement("nav");
        links.className = "row";
        for (const panel of panels.filter(p=>p.movie)) {
            const link = document.createElement("a");
            link.className = "btn";
            link.href = panel.name + "/comparison.mp4";
            link.textContent = panel.name + " · MP4";
            links.append(link);
        }
        main.replaceChildren(heading,note,links);
        throw error;
    }
}
const renderer = createRenderer();
renderer.setPixelRatio(Math.min(devicePixelRatio, 1.6));
renderer.autoClear = false;
const scene = new THREE.Scene(), camera = new THREE.OrthographicCamera(), detailCamera = new THREE.OrthographicCamera();
scene.background = new THREE.Color(LOOK.sky);
scene.add(new THREE.HemisphereLight(0xffffee, LOOK.ground, 2.2));
const light = new THREE.DirectionalLight(0xffffff, 2);
light.position.set(-20, -30, 50);
scene.add(light);
function groundMap() {
    const c = document.createElement("canvas");
    c.width = 1575;
    c.height = 1020;
    const ctx = c.getContext("2d");
    ctx.scale(15, 15);
    ctx.translate(52.5, 34);
    ctx.scale(1, -1);
    for (let i = 0; i < 10; i++) {
        ctx.fillStyle = LOOK.stripes[i % 2];
        ctx.fillRect(-52.5 + 10.5 * i, -34, 10.51, 68);
    }
    ctx.strokeStyle = LOOK.chalk;
    ctx.lineWidth = .2;
    ctx.strokeRect(-52.4, -33.9, 104.8, 67.8);
    function line(x, y, X, Y) { ctx.beginPath(); ctx.moveTo(x, y); ctx.lineTo(X, Y); ctx.stroke(); }
    function arc(x, y, r, a, b) { ctx.beginPath(); ctx.arc(x, y, r, a, b); ctx.stroke(); }
    line(0, -34, 0, 34);
    arc(0, 0, 9.15, 0, 2 * Math.PI);
    for (const s of [-1, 1]) {
        const g = s * 52.5;
        ctx.strokeRect(g, -20.16, -s * 16.5, 40.32);
        ctx.strokeRect(g, -9.16, -s * 5.5, 18.32);
        ctx.fillStyle = LOOK.chalk;
        ctx.fillRect(g - s * 11 - .12, -.12, .24, .24);
        ctx.save();
        ctx.beginPath();
        ctx.rect(-36, -34, 72, 68);
        ctx.clip();
        arc(g - s * 11, 0, 9.15, 0, 2 * Math.PI);
        ctx.restore();
    }
    return new THREE.CanvasTexture(c);
}
const mask = { value: Array.from({ length: 12 }, () => new THREE.Vector2()) }, num = { value: 0 };
const turf = new THREE.ShaderMaterial({
    uniforms: {grass:{value:groundMap()}, poly:mask, n:num, veil:{value:new THREE.Vector3(...LOOK.veil)}, veilMix:{value:LOOK.veilMix}},
    vertexShader: `
        varying vec2 fieldPoint;
        varying vec2 texturePoint;
        void main() {
            fieldPoint = position.xy;
            texturePoint = uv;
            gl_Position = projectionMatrix * modelViewMatrix * vec4(position,1.);
        }`,
    fragmentShader: `
        varying vec2 fieldPoint;
        varying vec2 texturePoint;
        uniform sampler2D grass;
        uniform vec2 poly[12];
        uniform int n;
        uniform vec3 veil;
        uniform float veilMix;
        void main() {
            bool inside = false;
            for (int i=0; i<12; i++) {
                if (i>=n) break;
                int nextIndex=i+1;
                if (nextIndex==n) nextIndex=0;
                vec2 a=poly[i], b=poly[nextIndex];
                if ((a.y>fieldPoint.y)!=(b.y>fieldPoint.y)) {
                    float crossing=(b.x-a.x)*(fieldPoint.y-a.y)/(b.y-a.y)+a.x;
                    if(fieldPoint.x<crossing) inside=!inside;
                }
            }
            vec3 paint=texture2D(grass,texturePoint).rgb;
            vec3 faded=mix(paint,veil,veilMix);
            gl_FragColor=vec4(inside?paint:faded,1.);
        }`
});
const apron = new THREE.Mesh(new THREE.PlaneGeometry(111, 74), new THREE.MeshBasicMaterial({ color: LOOK.apron }));
apron.position.z = -.02;
scene.add(apron);
scene.add(new THREE.Mesh(new THREE.PlaneGeometry(105, 68), turf));
for (const s of [-1, 1]) {
    const x = 52.5 * s, pts = [V(x, -3.66, 0), V(x, -3.66, 2.44), V(x, 3.66, 2.44), V(x, 3.66, 0)];
    scene.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts), new THREE.LineBasicMaterial({ color: new THREE.Color(LOOK.chalk) })));
}
const meshes = {};
for (const [key, geo] of Object.entries({ rod: new THREE.CylinderGeometry(1, 1, 1, 10), ball: new THREE.SphereGeometry(1, 10, 8), tip: new THREE.ConeGeometry(1, 1, 10), ring: new THREE.TorusGeometry(1, .16, 6, 28) })) {
    const m = new THREE.InstancedMesh(geo, new THREE.MeshStandardMaterial({ roughness: .84 }), 4000);
    m.frustumCulled = false;
    m.count = 0;
    scene.add(m);
    meshes[key] = m;
    // A translucent twin for people nobody saw in this frame (see `inferred`).
    const pale = new THREE.InstancedMesh(geo, new THREE.MeshStandardMaterial({ roughness: .84, transparent: true, opacity: .34, depthWrite: false }), 4000);
    pale.frustumCulled = false;
    pale.count = 0;
    scene.add(pale);
    meshes[key + "~"] = pale;
}
// The ball is one object, so a position filled in between sightings can be translucent.
const ballMesh = new THREE.Mesh(new THREE.SphereGeometry(.2, 16, 12), new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: .5, transparent: true }));
const ballRing = new THREE.Mesh(new THREE.TorusGeometry(.44, .05, 6, 28), new THREE.MeshBasicMaterial({ color: 0xfff1a8, transparent: true }));
// A ball in the air (ball.z > 0) also gets a shadow on the pitch under it, a thin
// post from the shadow up to it, and the path of the flight so far.
const ballShadow = new THREE.Mesh(new THREE.CircleGeometry(.26, 20), new THREE.MeshBasicMaterial({ color: 0x0c1f18, transparent: true, opacity: .55, depthWrite: false }));
const ballPost = new THREE.Mesh(new THREE.CylinderGeometry(.025, .025, 1, 6).rotateX(Math.PI / 2), new THREE.MeshBasicMaterial({ color: 0xfff1a8, transparent: true, opacity: .7 }));
const TRAIL = 40;
const ballTrail = new THREE.Line(new THREE.BufferGeometry().setAttribute("position", new THREE.BufferAttribute(new Float32Array((TRAIL + 1) * 3), 3)), new THREE.LineBasicMaterial({ color: 0xfff1a8, transparent: true, opacity: .8 }));
ballTrail.frustumCulled = false;
for (const part of [ballMesh, ballRing, ballShadow, ballPost, ballTrail]) {
    part.visible = false;
    scene.add(part);
}
const transform = new THREE.Object3D(), up = V(0, 1, 0), color = new THREE.Color(), other = new THREE.Color(), basis = new THREE.Matrix4();
// `side` fixes the roll about `dir`: local x lies along it (both unit, perpendicular).
function shape(kind, at, scale, dir, tint, side) {
    const m = meshes[veiled ? kind + "~" : kind], i = m.count++;
    transform.position.copy(at);
    transform.scale.copy(scale);
    if (pivot) {
        transform.position.sub(pivot).multiplyScalar(mag).add(pivot);
        transform.scale.multiplyScalar(mag);
    }
    transform.quaternion.identity();
    if (dir && side)
        transform.quaternion.setFromRotationMatrix(basis.makeBasis(side, dir, side.clone().cross(dir)));
    else if (dir)
        transform.quaternion.setFromUnitVectors(up, dir);
    transform.updateMatrix();
    m.setMatrixAt(i, transform.matrix);
    m.setColorAt(i, color.set(tint));
}
function ball(at, r, tint) { shape("ball", at, V(r, r, r), null, tint); }
function rod(a, b, r, tint) { const v = b.clone().sub(a), h = v.length(); if (h < 1e-6)
    return; shape("rod", a.clone().lerp(b, .5), V(r, h, r), v.normalize(), tint); }
// One accessor per view, so "before" shows per-frame output untouched and
// "after" shows the stabilised track positions with bridged poses.
const view = p => smooth
    ? { at: p.foot, level: p.smoothLevel, joints: p.smoothJoints, yaw: p.smoothYaw, knees: p.smoothKnees, arrow: !p.withheld }
    : { at: p.foot_xyz_m, level: p.level, joints: p.joints_world_m, yaw: p.yaw_deg, knees: p.knees_deg, arrow: true };
// A refused frame bracketed by accepted frames shows its flow-carried layer by
// default; one that only has accepted frames on one side needs the checkbox.
const bracketed = f => f.carried.span.every(d => d != null);
const carriedLayer = f => smooth && f.mode === "rejected" && f.carried && (carriedOn || bracketed(f)) ? f.carried : null;
function people(f) {
    return (carriedLayer(f)?.players ?? f.players).filter(p => view(p).at);
}
function footprint(f) {
    if (!smooth) return f.visible || [];
    return carriedLayer(f)?.visible || f.visibleSmooth || f.visible || [];
}
const tintOf = p => kitColors ? (palette[p.team] ?? neutral[p.team] ?? neutral.unknown) : 0xe9d4af;
const flat = V(0, 0, 1), skin = 0xf2cfae, hair = 0x2a211b;
const tone = (tint, to, k) => color.set(tint).lerp(other.set(to), k).getHex();
const turn = (a, b) => ((b - a + 540) % 360) - 180;
const layerOn = f => f.mode !== "rejected" || !!carriedLayer(f);
// What one frame says about one person, as the drawing code takes it.
function still(p) {
    const v = view(p);
    return { p, at: [v.at[0], v.at[1]], level: v.level, joints: v.joints, yaw: v.yaw, arrow: v.arrow };
}
// The same person in two neighbouring frames, `w` of the way from p to q. The
// position always blends. Heading and limbs blend only inside one form and one
// continuous turn; otherwise the nearer frame's form stands on the blended spot.
function mix(p, q, w) {
    const a = view(p), b = view(q), n = w < .5 ? a : b;
    const at = [a.at[0] + (b.at[0] - a.at[0]) * w, a.at[1] + (b.at[1] - a.at[1]) * w];
    const out = { p: w < .5 ? p : q, at, level: n.level, yaw: n.yaw, arrow: n.arrow };
    const same = a.level === b.level && a.yaw != null && b.yaw != null && a.arrow === b.arrow;
    const d = same ? turn(a.yaw, b.yaw) : 0;
    if (same)
        out.yaw = (a.yaw + d * w + 360) % 360;
    if (same && a.joints && b.joints && Math.abs(d) <= 60)
        out.joints = a.joints.map((j, k) => [0, 1, 2].map(c => {
            const from = j[c] - (c < 2 ? a.at[c] : 0), to = b.joints[k][c] - (c < 2 ? b.at[c] : 0);
            return from + (to - from) * w + (c < 2 ? at[c] : 0);
        }));
    else if (n.joints)
        out.joints = n.joints.map(j => [j[0] - n.at[0] + at[0], j[1] - n.at[1] + at[1], j[2]]);
    return out;
}
// Everyone to draw at fractional frame `tau`. A person present in only one of
// the two frames is shown while that frame is the nearer one.
function blend(tau) {
    const a = Math.floor(tau), w = tau - a, fa = data.frames[a], fb = data.frames[a + 1];
    if (!smooth || w < 1e-3 || !fb)
        return people(fa).map(still);
    const next = new Map(people(fb).map(q => [q.id, q])), out = [];
    for (const p of people(fa)) {
        const q = next.get(p.id);
        next.delete(p.id);
        if (q)
            out.push(mix(p, q, w));
        else if (w < .5)
            out.push(still(p));
    }
    if (w >= .5)
        for (const q of next.values())
            out.push(still(q));
    return out;
}
function footprintAt(tau) {
    const a = Math.floor(tau), w = tau - a, fa = data.frames[a], fb = data.frames[a + 1];
    if (!smooth || w < 1e-3 || !fb)
        return footprint(fa);
    const A = footprint(fa), B = footprint(fb);
    // Same outline a little further on: move its corners. Anything else switches at the half-way point.
    if (A.length && A.length === B.length && A.every((v, i) => Math.hypot(v[0] - B[i][0], v[1] - B[i][1]) < 3))
        return A.map((v, i) => [v[0] + (B[i][0] - v[0]) * w, v[1] + (B[i][1] - v[1]) * w]);
    return w < .5 ? A : B;
}
function ballAt(tau) {
    const a = Math.floor(tau), w = tau - a, fa = data.frames[a], fb = data.frames[a + 1];
    const A = fa.ball && layerOn(fa) ? fa.ball : null;
    if (!smooth || w < 1e-3 || !fb)
        return A;
    const B = fb.ball && layerOn(fb) ? fb.ball : null;
    if (A && B)
        return { xy: [A.xy[0] + (B.xy[0] - A.xy[0]) * w, A.xy[1] + (B.xy[1] - A.xy[1]) * w], z: (A.z || 0) + ((B.z || 0) - (A.z || 0)) * w, seen: (w < .5 ? A : B).seen, air: (w < .5 ? A : B).air };
    return w < .5 ? A : B;
}
// The flight the ball is in at tau, as [x, y, z] from its start (at most TRAIL frames back) to now.
function flightPath(tau, now) {
    const a = Math.floor(tau), out = [];
    let first = a;
    while (first > 0 && a - first < TRAIL - 1 && data.frames[first].ball && data.frames[first].ball.air && data.frames[first - 1].ball)
        first--;
    for (let i = first; i <= a; i++) {
        const b = data.frames[i].ball;
        if (b)
            out.push([b.xy[0], b.xy[1], b.z || 0]);
    }
    out.push([now.xy[0], now.xy[1], now.z || 0]);
    return out;
}
// Two-tone head: light face and nose to the front, dark hair behind. Without a
// decided front the head stays a plain ball in the kit colour.
function headOf(at, f, sure, tint) {
    if (!sure) {
        ball(at, .13, tint);
        return;
    }
    ball(at.clone().addScaledVector(f, -.03).add(V(0, 0, .025)), .128, hair);
    ball(at.clone().addScaledVector(f, .045), .105, skin);
    shape("tip", at.clone().addScaledVector(f, .17), V(.035, .09, .035), f, skin);
}
// Light bib on the chest, dark plate on the back.
function plates(chest, f, side, tint) {
    // On a light kit a white bib would vanish, so the bib is a shade darker instead.
    const c = color.set(tint), pale = .299 * c.r + .587 * c.g + .114 * c.b > .55;
    shape("rod", chest.clone().addScaledVector(f, .135), V(.11, .03, .14), f, pale ? tone(tint, 0x000000, .25) : tone(tint, 0xffffff, .8), side);
    shape("rod", chest.clone().addScaledVector(f, -.135), V(.11, .03, .14), f, tone(tint, 0x000000, .6), side);
}
function arrowAt(foot, deg, z, length, r, tint) {
    const a = deg * Math.PI / 180, d = V(Math.cos(a), Math.sin(a), 0), base = foot.clone().add(V(0, 0, z)), end = base.clone().addScaledVector(d, length);
    rod(base, end, r, tint);
    shape("tip", end.clone().addScaledVector(d, 2.5 * r), V(2.7 * r, 6 * r, 2.7 * r), d, tint);
}
// Lost behind somebody: the position is worked out from where the same track was
// seen before and after, so the figure is see-through and stands in a broken ring.
const inferred = p => smooth && p.filled;
function brokenRing(foot, r, tint) {
    for (let k = 0; k < 8; k++) {
        const at = q => foot.clone().add(V(r * Math.cos(q), r * Math.sin(q), .05));
        rod(at(k * Math.PI / 4), at(k * Math.PI / 4 + .42), .035, tint);
    }
}
function body(item) {
    const p = item.p, foot = V(item.at[0], item.at[1], 0), tint = tintOf(p), sure = item.yaw != null && item.arrow;
    let kind = "marker";
    stand.set(p.id, item.at);
    veiled = inferred(p);
    if (topView)  // Tactics-board disc: formations stay readable from straight above.
        shape("rod", foot.clone().add(V(0, 0, .02)), V(.8, .04, .8), flat, tint);
    pivot = foot;
    // The torus already lies in the pitch plane, so rings take no rotation.
    if (p.id === track)
        shape("ring", foot.clone().add(V(0, 0, .03)), V(.78, .78, .25), null, 0xffd24a);
    if (item.level === "skeleton" && item.joints) {
        kind = "capsule";
        const j = item.joints.map(a => V(...a)), mid = (a, b) => j[a].clone().lerp(j[b], .5), hips = mid(11, 12), shoulders = mid(5, 6), head = mid(3, 4);
        for (const [a, b, r] of [[5, 7, .052], [7, 9, .045], [6, 8, .052], [8, 10, .045], [11, 13, .075], [13, 15, .065], [12, 14, .075], [14, 16, .065], [5, 6, .095], [11, 12, .095]]) {
            rod(j[a], j[b], r, tint);
            ball(j[b], r, tint);
        }
        rod(hips, shoulders, .14, tint);
        rod(shoulders, head, .07, tint);
        // The front as the joints themselves have it: left-to-right across the torso, crossed with its long axis.
        const side = j[5].clone().sub(j[6]).add(j[11]).sub(j[12]), f = side.clone().cross(shoulders.clone().sub(hips));
        const known = sure && side.length() > 1e-6 && f.length() > 1e-6;
        if (known) {
            f.normalize();
            side.normalize();
            plates(hips.clone().lerp(shoulders, .62), f, side, tint);
        }
        headOf(head, f, known, tint);
    }
    else if (item.level === "heading" && sure) {
        // Heading without a measured pose: a standing piece on a base that only
        // turns. One pillar for both legs and no arms, so it cannot be read as a pose.
        kind = "upright";
        // Crouching or on the ground (`low`, the share of their standing height): the piece is cut down to it.
        const tall = smooth && p.low ? p.low : 1, z = h => foot.clone().add(V(0, 0, h * tall));
        const a = item.yaw * Math.PI / 180, f = V(Math.cos(a), Math.sin(a), 0), side = V(-Math.sin(a), Math.cos(a), 0), plain = tone(tint, 0x9aa7a0, .5);
        shape("rod", z(.04), V(.3, .08, .3), flat, plain);
        rod(z(.08), z(.9), .1, plain);
        rod(z(.88), z(1.42), .15, tint);
        const l = z(1.38).addScaledVector(side, .19), r = z(1.38).addScaledVector(side, -.19);
        rod(l, r, .08, tint);
        ball(l, .08, tint);
        ball(r, .08, tint);
        rod(z(1.42), z(1.6), .07, tint);
        plates(z(1.2), f, side, tint);
        headOf(z(1.63), f, true, tint);
    }
    else if (inferred(p))
        kind = "ring";  // No heading either: only the broken ring below.
    else {
        shape("rod", foot.clone().add(V(0, 0, .10)), V(.36, .2, .36), flat, tint);
    }
    kinds.set(p.id, kind);
    if (veiled) {
        veiled = false;
        brokenRing(foot, .62, tint);
        veiled = true;
    }
    if (sure)  // Withheld: the track cannot tell front from back here.
        arrowAt(foot, item.yaw, .15, 1.0, .052, 0x04bfce);
    if (priorOn && smooth && p.priorYaw != null)  // The earlier depth-based heading, for comparison.
        arrowAt(foot, p.priorYaw, .1, .85, .03, 0x9b9b9b);
    if (courseOn && p.v && Math.hypot(p.v[0], p.v[1]) >= 3)
        arrowAt(foot, Math.atan2(p.v[1], p.v[0]) * 180 / Math.PI, .2, 1.25, .03, 0xffffff);
    pivot = null;
    veiled = false;
    if (trails) {
        // The last second of this track, in the same view.
        let last = foot;
        const a = Math.floor(phase);
        for (let k = phase - a > 1e-3 ? 0 : 1; k <= Math.round(data.fps) && a - k >= 0; k++) {
            const q = people(data.frames[a - k]).find(q => q.id === p.id);
            if (!q) break;
            const at = view(q).at, next = V(at[0], at[1], 0);
            rod(last.clone().add(V(0, 0, .03)), next.clone().add(V(0, 0, .03)), .045, tint);
            last = next;
        }
    }
}
function look(cam, target, halfHeight, aspect, angle, tilt) {
    cam.left = -halfHeight * aspect;
    cam.right = -cam.left;
    cam.top = halfHeight;
    cam.bottom = -halfHeight;
    cam.near = .01;
    cam.far = 260;
    const dir = V(Math.sin(angle) * Math.cos(tilt), -Math.cos(angle) * Math.cos(tilt), Math.sin(tilt));
    cam.position.copy(target).addScaledVector(dir, 120);
    cam.up.set(-Math.sin(angle), Math.cos(angle), 0);
    cam.lookAt(target);
    cam.updateProjectionMatrix();
}
// Half the height of the overview, in metres.
function span(w, h) {
    const half = topView ? Math.max(38, 57 / (w / h)) : Math.max(15, overviewSize[0] * .59 / (w / h), overviewSize[1] * .59 * Math.sin(elevation) + 2);
    return half / zoom;
}
// A standing figure is drawn at least about 36 px tall, at most 2.5 times life size.
function magnification() {
    const w = pitch.clientWidth, h = pitch.clientHeight;
    return w && h ? Math.min(2.5, Math.max(1, 36 / (1.8 * h / (2 * span(w, h))))) : 1;
}
function world() {
    if (!data)
        return;
    const p = track != null && stand.has(track);
    const w = pitch.clientWidth, h = pitch.clientHeight;
    if (pitch.width !== Math.floor(w * renderer.getPixelRatio()) || pitch.height !== Math.floor(h * renderer.getPixelRatio()))
        renderer.setSize(w, h, false);
    renderer.setScissorTest(false);
    renderer.setViewport(0, 0, w, h);
    look(camera, topView ? V() : overviewCenter, span(w, h), w / h, az, topView ? Math.PI / 2 : elevation);
    renderer.clear();
    renderer.render(scene, camera);
    el("detail").hidden = !p;
    if (p) {
        const iw = Math.round(w * .24), ih = Math.round(h * .42), left = w - iw, bottom = 0;
        renderer.setScissorTest(true);
        renderer.setScissor(left, bottom, iw, ih);
        renderer.setViewport(left, bottom, iw, ih);
        const at = stand.get(track), target = V(at[0], at[1], .85 * mag);
        look(detailCamera, target, 1.5 * mag, iw / ih, az, .27);
        renderer.clear();
        renderer.render(scene, detailCamera);
        renderer.setScissorTest(false);
        el("detail").textContent = "Track " + track + " · close-up";
    }
}
// Draw the scene at fractional frame `tau`. Whole numbers show that frame as it is.
function draw(tau) {
    if (!data)
        return;
    phase = tau;
    mag = magnification();
    const poly = footprintAt(tau), b = ballAt(tau);
    num.value = poly.length;
    poly.forEach((v, i) => mask.value[i].set(...v));
    for (const m of Object.values(meshes))
        m.count = 0;
    kinds.clear();
    stand.clear();
    blend(tau).forEach(body);
    for (const m of Object.values(meshes)) {
        m.instanceMatrix.needsUpdate = true;
        if (m.instanceColor)
            m.instanceColor.needsUpdate = true;
    }
    // Heights are drawn at the figures' magnification, so a ball at head height
    // stays at head height; positions on the pitch are never scaled.
    const high = b ? (b.z || 0) * mag : 0, aloft = high > .05;
    ballMesh.visible = ballRing.visible = !!b;
    ballShadow.visible = ballPost.visible = ballTrail.visible = aloft;
    if (b) {
        ballMesh.position.set(b.xy[0], b.xy[1], .2 * mag + high);
        ballMesh.scale.setScalar(mag);
        ballRing.position.set(b.xy[0], b.xy[1], .03);
        ballRing.scale.setScalar(mag);
        ballMesh.material.opacity = b.seen === false ? .4 : 1;
        ballRing.material.opacity = (b.seen === false ? .35 : .9) * (aloft ? .5 : 1);
    }
    if (aloft) {
        ballShadow.position.set(b.xy[0], b.xy[1], .035);
        ballShadow.scale.setScalar(mag);
        ballPost.position.set(b.xy[0], b.xy[1], high / 2 + .1 * mag);
        ballPost.scale.set(mag, mag, high);
        const pts = flightPath(tau, b), at = ballTrail.geometry.attributes.position;
        pts.forEach((q, i) => at.setXYZ(i, q[0], q[1], .2 * mag + q[2] * mag));
        ballTrail.geometry.setDrawRange(0, pts.length);
        at.needsUpdate = true;
    }
    world();
}
// The stabilised view runs between frames only while the video is actually playing.
const animating = () => !!data && smooth && !vid.paused && !vid.seeking && !vid.ended && vid.readyState >= 2;
// Where the display clock stands, in data frames. A video frame stays on screen
// for one frame period, so the scene runs from half a frame before it to half a
// frame after: centred on what the viewer sees. The clock advances with wall
// time, leans towards the video's own clock, and never passes the frame on
// screen by more than that half frame, so a stalled video stalls the scene.
function liveTau(now) {
    const fps = data.fps, rate = vid.playbackRate, last = data.count - 1;
    const shown = (anchor ? anchor.media : vid.currentTime) * fps;
    const target = anchor ? shown - .5 + Math.min(1, Math.max(0, now - anchor.wall) / 1000 * rate * fps) : shown - .5;
    if (!live || Math.abs(live.tau - target) > 1.5)
        live = { tau: target, wall: now };
    else {
        const ahead = live.tau + (now - live.wall) / 1000 * rate * fps;
        live.tau = ahead + (target - ahead) * .12;
        if (anchor)
            live.tau = Math.min(shown + .5, Math.max(shown - 1, live.tau));
        live.wall = now;
    }
    return Math.max(0, Math.min(last, live.tau));
}
function tick(now) {
    requestAnimationFrame(tick);
    if (animating())
        draw(liveTau(now));
}
function refresh() {
    if (!data)
        return;
    const f = data.frames[index], shown = people(f), p = shown.find(p => p.id === track);
    const carried = carriedLayer(f);
    const levels = {skeleton:0, heading:0, position:0};
    let held = 0, bridged = 0;
    for (const player of shown) {
        levels[view(player).level]++;
        if (smooth) { held += player.held; bridged += player.filled; }
    }
    el("frameCounts").textContent = "This frame: capsule "+levels.skeleton+" · heading only "+levels.heading+" · position only "+levels.position+(smooth ? " (pose held over "+held+" · bridged "+bridged+")" : "");
    el("stamp").textContent = data.name + " · frame " + f.frame;
    el("gate").textContent = (carried ? "refused frame · carried along optical flow" : modes[f.mode]) + " · " + (smooth ? "stabilized" : "per-frame");
    el("gate").dataset.mode = f.mode;
    el("reject").textContent = f.mode !== "rejected" ? "" : carried
        ? (bracketed(f) ? "Refused frame · calibration carried along optical flow from passed frames on both sides (this frame failed the gate)" : "Refused frame · calibration carried from passed frames on one side only; it drifts with distance")
        : "Refused, pitch left empty · " + (f.reason || "not enough pitch-line evidence");
    el("time").value = index;
    el("clock").textContent = (index / data.fps).toFixed(2) + " / " + (data.count / data.fps).toFixed(2) + " s";
    el("prev").disabled = index === 0;
    el("next").disabled = index === data.count - 1;
    el("box").hidden = !p || !p.box;
    if (p && p.box) {
        const [x, y, X, Y] = p.box, ww = vid.videoWidth || 1920, hh = vid.videoHeight || 1080;
        Object.assign(el("box").style, { left: 100 * x / ww + "%", top: 100 * y / hh + "%", width: 100 * (X - x) / ww + "%", height: 100 * (Y - y) / hh + "%" });
        el("box").firstElementChild.textContent = "#" + p.id;
    }
    const v = p && view(p);
    el("person").textContent = p ? "Track " + p.id + " · " + roles[p.team] + " · " + tiers[v.level] + (v.yaw != null && v.arrow ? " · torso " + Math.round(v.yaw) + "°" : "") + (smooth && p.withheld ? " · weak heading evidence, arrow withheld" : "") + (smooth && p.reversed && !p.withheld ? " · heading flipped along the track" : "") + (v.level === "skeleton" && v.knees ? " · left knee " + Math.round(v.knees[0]) + "° / right knee " + Math.round(v.knees[1]) + "°" : "") + (smooth && p.held ? " · pose held over from a neighbouring frame" : "") + (smooth && p.filled ? " · bridged (not seen in this frame)" : "") + (smooth && p && p.low ? " · low posture (about " + Math.round(100 * p.low) + "% of standing height)" : "") : track != null ? "Track " + track + " has no output in this frame" : "";
    if (!animating())  // Playing, the display-rate loop draws; otherwise show this whole frame.
        draw(index);
}
const title = name => ({ "SNGS-082-full": "Match 5 · shot on target, 30 s", "SNGS-122-full": "Match 7 · free kick, 30 s", "SNGS-200-full": "Match 11 · shot on target, 30 s", "CHAL-014-full": "Challenge match A · set piece in the box, 30 s", "CHAL-183-full": "Challenge match B · counter-attack, 30 s", "DFL-A21-60": "Bundesliga minute 1 · game 1, first half", "DFL-B28-60": "Bundesliga minute 2 · game 1, second half", "DFL-C48-60": "Bundesliga minute 3 · game 2, first half (hard shadows)", "DFL-D66-60": "Bundesliga minute 4 · game 2, second half (hard shadows)", "DFL-E38-60": "Bundesliga minute 5 · game 3 (high, far camera)", "DFL-E78-60": "Bundesliga minute 6 · game 3 (high, far camera)", "SNGS-023": "Match 2 · regular broadcast", "SNGS-023-full": "Match 2 · full 30 s", "SNGS-040-full": "Match 3 · corner to counter, 30 s", "SNGS-140-full": "Match 8 · corner in the box, 30 s", "DFL-full": "Bundesliga · full 30 s", "SNGS-094": "Match 5 · cross-match hard case", "DFL-2e57b9": "Bundesliga · far wide view", "DFL-touchline": "Bundesliga · touchline duel", "SNGS-190": "Match 11 · refusal retest" }[name] || name);
const clamp = i => Math.max(0, Math.min(data.count - 1, i));
function syncClock(t) { if (!data)
    return; const i = clamp(Math.floor(t * data.fps + 1e-4)); if (i !== index) {
    index = i;
    refresh();
} }
function watch(v) {
    if (v !== version)
        return;
    if (vid.requestVideoFrameCallback) {
        frameCallback = vid.requestVideoFrameCallback((_, meta) => { if (v !== version)
            return; anchor = { media: meta.mediaTime, wall: meta.expectedDisplayTime }; if (!vid.seeking)
            syncClock(meta.mediaTime); watch(v); });
    }
    else {
        frameCallback = requestAnimationFrame(() => { if (v !== version)
            return; if (!vid.seeking)
            syncClock(vid.currentTime); watch(v); });
    }
}
function seek(i) {
    if (!data || vid.readyState < 1)
        return;
    vid.pause();
    vid.currentTime = (clamp(i) + .12) / data.fps;
}
function flag(btn, on) { el(btn).setAttribute("aria-pressed", String(on)); }
function markEvents() {
    const m = el("marks");
    m.replaceChildren();
    for (const f of data.frames) {
        const i = document.createElement("i");
        i.style.background = { "native-camera": "#93b59a", "subset-recovery": "#e2ab53", rejected: "#b94c3b", skipped: "#c9dccd" }[f.mode];
        m.append(i);
    }
    el("goBody").hidden = !stats.withSkeleton;
    el("goRecover").hidden = !stats.modes["subset-recovery"];
    el("goReject").hidden = !stats.rejected.length;
    el("goJump").hidden = !stats.jumps.length;
}
function choosePerson(id) { track = id; el("track").value = id == null ? "" : String(id); refresh(); }
async function loadClip(name) {
    const v = ++version;
    vid.pause();
    data = null;
    el("capture").style.visibility = "hidden";
    if (frameCallback !== null) {
        if (vid.cancelVideoFrameCallback)
            vid.cancelVideoFrameCallback(frameCallback);
        else
            cancelAnimationFrame(frameCallback);
    }
    el("play").disabled = true;
    const script = document.createElement("script");
    script.src = name + "/data.js";
    await new Promise((ok, fail) => { script.onload = ok; script.onerror = () => fail(new Error("Cannot load " + name)); document.head.append(script); });
    script.remove();
    if (v !== version)
        return;
    data = window.clipData;
    index = 0;
    anchor = live = null;
    const anyone = test => data.frames.some(f => (f.carried?.players ?? f.players).some(test));
    el("priorWrap").hidden = !anyone(p => p.priorYaw != null);
    el("courseWrap").hidden = !anyone(p => p.v != null);
    stats = panels.find(p => p.name === name).stats;
    palette = Object.fromEntries(Object.entries(data.kits || {}).map(([k, v]) => [k, new THREE.Color(v).getHex()]));
    el("legend").replaceChildren(...["left", "right", "keeper-left", "official"].map(key => {
        const item = document.createElement("span"), dot = document.createElement("i");
        dot.style.background = "#" + (palette[key] ?? neutral[key]).toString(16).padStart(6, "0");
        item.append(dot, key === "keeper-left" ? "keeper" : roles[key]);
        return item;
    }));
    const steps = stats.stepsOver12, after = stats.stepsOver12Smooth;
    el("stability").textContent = "Steps over 12 m/s within a track: per-frame " + steps[0] + "/" + steps[1] + " → stabilized " + after[0] + "/" + after[1] + " · pop-ups and vanishings " + stats.entriesExits + " → " + stats.entriesExitsSmooth + " · tier changes " + stats.levelChanges + " → " + stats.levelChangesSmooth + " · pose held over " + stats.held + " person-frames · bridged " + stats.bridged + " person-frames" + (stats.stitched ? " (mid-pitch breaks rejoined: " + stats.stitched.length + ")" : "") + (stats.low ? " · low posture " + stats.low + " person-frames" : "") + (stats.typicalHeight ? " · calibration self-check: median person height " + stats.typicalHeight.toFixed(2) + " m" : "")
        + (stats.headingTurns ? " · heading-arrow flips of 150° or more between frames: per-frame " + stats.headingTurns.raw[1] + " → stabilized " + stats.headingTurns.smooth[1] + " (left/right labels swapped " + stats.reversed + " person-frames, withheld for weak evidence " + stats.arrowsWithheld + " person-frames)" : "")
        + (stats.sprint && stats.sprint.new[1] ? " · sprinting players (5 m/s or faster) whose arrow is within 45° of their run: new heading " + stats.sprint.new[0] + "/" + stats.sprint.new[1] + (stats.sprint.prior[1] ? ", old heading " + stats.sprint.prior[0] + "/" + stats.sprint.prior[1] : "") : "")
        + (stats.ball && stats.ball.frames ? " · ball " + stats.ball.frames + " frames (" + stats.ball.detected + " detected, the rest filled across short gaps" + (stats.ball.air ? "; " + stats.ball.air + " in the air, height fitted from the touch points at both ends and the arc" : "") + ")" : "");
    el("carryWrap").hidden = !data.frames.some(f => f.carried && !bracketed(f));
    const area = data.frames.find(f => f.visible?.length)?.visible;
    overviewCenter = V();
    overviewSize = [105, 68];
    if (area) {
        const x = area.map(v => v[0]), y = area.map(v => v[1]), xl = Math.min(...x), xh = Math.max(...x), yl = Math.min(...y), yh = Math.max(...y);
        overviewCenter = V((xl + xh) / 2, (yl + yh) / 2, .6);
        overviewSize = [xh - xl, yh - yl];
    }
    // Choose a visible track that stays inspectable during this clip.
    const roster = new Map();
    for (const frame of data.frames) {
        for (const player of frame.players) {
            if (!player.foot) continue;
            const height = player.smoothLevel === "skeleton" && player.box ? player.box[3] - player.box[1] : 0;
            roster.set(player.id, (roster.get(player.id) || 0) + height);
        }
    }
    const firstPeople = (data.frames.find(frame=>frame.players.length)?.players || []).filter(player => player.foot);
    const firstIds = new Set(firstPeople.map(player => player.id));
    const best = [...roster].filter(([id]) => firstIds.has(id)).sort((a,b) => b[1] - a[1])[0];
    track = best?.[0] ?? null;
    el("track").replaceChildren(new Option("Close-up off", ""), ...[...roster.keys()].sort((a, b) => a - b).map(id => new Option("Track " + id, id)));
    el("track").value = track == null ? "" : String(track);
    el("time").max = data.count - 1;
    const counts = stats.modes, native = counts["native-camera"] || 0, recovered = counts["subset-recovery"] || 0;
    const skipped = counts.skipped || 0;
    el("counts").textContent = "native " + native + " · subset recovery " + recovered + " · refused " + (counts.rejected || 0) + (skipped ? " · borrowed " + skipped : "");
    el("coverage").textContent = "pass rate " + ((native + recovered) * 100 / Math.max(1, data.count - skipped)).toFixed(1) + "% · " + data.count + " frames" + (skipped ? " (" + (data.count - skipped) + " frames calibrated)" : "");
    el("movie").href = name + "/comparison.mp4";
    el("movie").hidden = !panels.find(p => p.name === name).movie;
    markEvents();
    vid.src = name + "/original.mp4";
    vid.load();
    vid.playbackRate = +el("speed").value;
    watch(v);
    refresh();
}
async function toggle() {
    if (!data) return;
    if (!vid.paused) {
        vid.pause();
        return;
    }
    if (vid.ended) vid.currentTime = 0;
    await vid.play();
}
vid.addEventListener("loadeddata", () => {
    if (!data || !vid.currentSrc.endsWith(data.name + "/original.mp4")) return;
    el("capture").style.visibility = "visible";
    el("play").disabled = false;
    refresh();
});
// A seek lands on a whole frame; drop the running clock so nothing is drawn between frames.
vid.addEventListener("seeked", () => { anchor = live = null; syncClock(vid.currentTime); refresh(); });
vid.addEventListener("play", () => el("play").textContent = "Pause");
vid.addEventListener("playing", () => { anchor = { media: vid.currentTime, wall: performance.now() }; live = null; });
vid.addEventListener("pause", () => { el("play").textContent = "Play"; refresh(); });
vid.addEventListener("ended", () => { el("play").textContent = "Replay"; syncClock(vid.duration); refresh(); });
el("play").onclick = toggle;
el("time").oninput = e => seek(+e.target.value);
el("prev").onclick = () => seek(index - 1);
el("next").onclick = () => seek(index + 1);
el("speed").onchange = e => vid.playbackRate = +e.target.value;
for (const key of ["smooth", "raw"]) {
    el(key).onclick = () => { smooth = key === "smooth"; flag("smooth", smooth); flag("raw", !smooth); refresh(); };
}
el("kits").onclick = () => { kitColors = !kitColors; flag("kits", kitColors); refresh(); };
el("trails").onclick = () => { trails = !trails; flag("trails", trails); refresh(); };
el("carry").onchange = e => { carriedOn = e.target.checked; refresh(); };
el("prior").onchange = e => { priorOn = e.target.checked; refresh(); };
el("course").onchange = e => { courseOn = e.target.checked; refresh(); };
for (const mode of ["split", "only3d", "onlyVideo"]) {
    el(mode).onclick = () => {
        el("capture").className = "panes " + mode;
        for (const other of ["split", "only3d", "onlyVideo"]) flag(other, other === mode);
        draw(phase);
    };
}
function setView(top) { topView = top; zoom = 1; az = .03; elevation = .74; flag("top", top); flag("orbit", !top); refresh(); }
el("top").onclick = () => setView(true);
el("orbit").onclick = () => setView(false);
el("track").onchange = e => choosePerson(e.target.value === "" ? null : +e.target.value);
vid.onclick = e => {
    if (!data)
        return;
    const r = vid.getBoundingClientRect(), x = (e.clientX - r.left) / r.width * vid.videoWidth, y = (e.clientY - r.top) / r.height * vid.videoHeight;
    const hit = people(data.frames[index]).filter(p => p.box && p.box[0] <= x && x <= p.box[2] && p.box[1] <= y && y <= p.box[3]);
    hit.sort((a, b) => (a.box[2] - a.box[0]) * (a.box[3] - a.box[1]) - (b.box[2] - b.box[0]) * (b.box[3] - b.box[1]));
    if (hit.length)
        choosePerson(hit[0].id);
};
el("goBody").onclick = () => {
    const solid = f => people(f).filter(p => view(p).level === "skeleton" && p.box);
    const frame = data.frames.slice(index).find(f => solid(f).length) || data.frames.find(f => solid(f).length);
    if (!frame)
        return;
    const players = solid(frame).sort((a, b) => (b.box[3] - b.box[1]) - (a.box[3] - a.box[1]));
    choosePerson(players[0].id);
    seek(frame.frame - data.first);
};
el("goRecover").onclick = () => {
    const candidates = data.frames.filter(f => f.mode === "subset-recovery");
    const event = candidates.find(f => f.frame > data.frames[index].frame) || candidates[0];
    if (event) seek(event.frame - data.first);
};
for (const [id, key] of [["goReject", "rejected"], ["goJump", "jumps"]]) {
    el(id).onclick = () => {
        const items = stats[key].map(x => typeof x === "number" ? { frame: x } : x), n = data.frames[index].frame;
        const event = items.find(p => p.frame > n) || items[0];
        if (event.id != null)
            choosePerson(event.id);
        seek(event.frame - data.first);
    };
}
pitch.onpointerdown = e => { drag = [e.clientX, e.clientY]; pitch.setPointerCapture(e.pointerId); };
pitch.onpointermove = e => { if (!drag)
    return; az -= (e.clientX - drag[0]) * .008; elevation = Math.max(.17, Math.min(1.56, elevation + (e.clientY - drag[1]) * .008)); const wasTop = topView; topView = false; flag("top", false); flag("orbit", true); drag = [e.clientX, e.clientY]; if (wasTop) refresh(); else world(); };
pitch.onpointerup = pitch.onpointercancel = () => { drag = null; draw(phase); };
pitch.addEventListener("wheel", e => { e.preventDefault(); zoom = Math.min(3, Math.max(.65, zoom * Math.exp(-e.deltaY * .0015))); draw(phase); }, { passive: false });
document.addEventListener("keydown", e => {
    if (["SELECT", "INPUT", "BUTTON", "A"].includes(document.activeElement.tagName))
        return;
    if ([" ", "ArrowRight", "ArrowLeft"].includes(e.key)) {
        e.preventDefault();
        if (e.key === " ")
            toggle();
        else
            seek(index + (e.key === "ArrowRight" ? 1 : -1));
    }
});
el("clip").replaceChildren(...panels.map(p => new Option(title(p.name), p.name)));
el("clip").onchange = e => loadClip(e.target.value);
setView(false);
new ResizeObserver(() => draw(phase)).observe(pitch.parentElement);
requestAnimationFrame(tick);
// The console opens a given clip as index.html#<clip>.
const wanted = () => panels.find(p => p.name === decodeURIComponent(location.hash.slice(1)));
const open = name => { el("clip").value = name; return loadClip(name); };
addEventListener("hashchange", () => { const p = wanted(); if (p && p.name !== el("clip").value) open(p.name); });
open((wanted() || panels[0]).name);
