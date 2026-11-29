import { useEffect, useMemo, useRef, useState } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import {
  ArrowsClockwise,
  Cube,
  Eye,
  Play,
  Pause,
  Sparkle,
  WarningCircle,
} from "@phosphor-icons/react";
import { api } from "../api";
import type { CorpusProjection3D, ProjectionPoint3D, ScoredChunk } from "../types";

const CATEGORY_COLORS: Record<string, string> = {
  databases: "#38bdf8",
  retrieval: "#10b981",
  backend: "#60a5fa",
  infrastructure: "#f59e0b",
  architecture: "#a78bfa",
  security: "#fb7185",
  evaluation: "#2dd4bf",
  observability: "#a3e635",
  incidents: "#fb923c",
  general: "#94a3b8",
};

interface HoveredInfo {
  point: ProjectionPoint3D;
  screenX: number;
  screenY: number;
  beforeRank?: number;
  afterRank?: number;
  rerankScore?: number | null;
}

export function VectorSpace3D({
  query,
  beforeChunks = [],
  afterChunks = [],
  heightClass = "h-[460px]",
  onInspectDoc,
}: {
  query: string;
  beforeChunks?: ScoredChunk[];
  afterChunks?: ScoredChunk[];
  heightClass?: string;
  onInspectDoc: (docId: string) => void;
}) {
  const containerRef = useRef<HTMLDivElement>(null);
  const controlsRef = useRef<OrbitControls | null>(null);
  const cameraRef = useRef<THREE.PerspectiveCamera | null>(null);

  const [projection, setProjection] = useState<CorpusProjection3D | null>(null);
  const [loading, setLoading] = useState(true);
  const [webglError, setWebglError] = useState<string | null>(null);
  const [autoRotate, setAutoRotate] = useState(true);
  const [showRrfLines, setShowRrfLines] = useState(true);
  const [showRerankLines, setShowRerankLines] = useState(true);
  const [activeCategory, setActiveCategory] = useState<string>("");
  const [hovered, setHovered] = useState<HoveredInfo | null>(null);

  const beforeRankMap = useMemo(() => {
    const m = new Map<string, number>();
    beforeChunks.forEach((c) => m.set(c.chunk_id, c.rank));
    return m;
  }, [beforeChunks]);

  const afterMap = useMemo(() => {
    const m = new Map<string, ScoredChunk>();
    afterChunks.forEach((c) => m.set(c.chunk_id, c));
    return m;
  }, [afterChunks]);

  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    api
      .corpusProjection(query)
      .then((data) => {
        if (!cancelled) setProjection(data);
      })
      .catch((err) => {
        if (!cancelled) {
          setWebglError(err instanceof Error ? err.message : "Failed to load 3D projection");
        }
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [query]);

  useEffect(() => {
    if (controlsRef.current) {
      controlsRef.current.autoRotate = autoRotate;
    }
  }, [autoRotate]);

  useEffect(() => {
    const container = containerRef.current;
    if (!container || !projection || projection.points.length === 0) return;

    let renderer: THREE.WebGLRenderer;
    try {
      renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, powerPreference: "high-performance" });
    } catch {
      setWebglError("WebGL context unavailable in this browser environment.");
      return;
    }

    setWebglError(null);
    const width = Math.max(container.clientWidth, 300);
    const height = Math.max(container.clientHeight, 260);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.setSize(width, height);
    container.innerHTML = "";
    container.appendChild(renderer.domElement);

    const scene = new THREE.Scene();

    const camera = new THREE.PerspectiveCamera(48, width / height, 0.1, 150);
    camera.position.set(11.5, 7.5, 13.5);
    cameraRef.current = camera;

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.06;
    controls.minDistance = 4;
    controls.maxDistance = 32;
    controls.autoRotate = autoRotate;
    controls.autoRotateSpeed = 0.65;
    controlsRef.current = controls;

    // Lighting
    const ambient = new THREE.AmbientLight(0xffffff, 0.8);
    const keyLight = new THREE.DirectionalLight(0x10b981, 1.3);
    keyLight.position.set(12, 16, 10);
    const rimLight = new THREE.DirectionalLight(0x38bdf8, 0.8);
    rimLight.position.set(-10, -8, -12);
    scene.add(ambient, keyLight, rimLight);

    // Subtle spatial reference grid + axis bounding frame
    const grid = new THREE.GridHelper(18, 18, 0x27272a, 0x18181c);
    grid.position.y = -7.8;
    scene.add(grid);

    const disposables: { dispose: () => void }[] = [];
    const interactiveMeshes: THREE.Mesh[] = [];
    const pointByUuid = new Map<string, ProjectionPoint3D>();

    const baseSphereGeo = new THREE.SphereGeometry(0.17, 18, 18);
    const topSphereGeo = new THREE.SphereGeometry(0.28, 24, 24);
    const ringGeo = new THREE.RingGeometry(0.36, 0.46, 32);
    disposables.push(baseSphereGeo, topSphereGeo, ringGeo);

    const pointCoords = new Map<string, THREE.Vector3>();

    projection.points.forEach((pt) => {
      if (activeCategory && pt.category !== activeCategory) return;

      const pos = new THREE.Vector3(pt.x, pt.y, pt.z);
      pointCoords.set(pt.chunk_id, pos);

      const isAfterTop = afterMap.has(pt.chunk_id);
      const isBeforeTop = beforeRankMap.has(pt.chunk_id);
      const colorHex = CATEGORY_COLORS[pt.category] ?? CATEGORY_COLORS.general;

      const mat = new THREE.MeshStandardMaterial({
        color: isAfterTop ? 0x10b981 : colorHex,
        emissive: isAfterTop ? 0x10b981 : isBeforeTop ? 0xf59e0b : 0x000000,
        emissiveIntensity: isAfterTop ? 0.65 : isBeforeTop ? 0.35 : 0.08,
        roughness: 0.3,
        metalness: 0.25,
        transparent: !isAfterTop && !isBeforeTop,
        opacity: isAfterTop || isBeforeTop ? 1.0 : 0.72,
      });
      disposables.push(mat);

      const mesh = new THREE.Mesh(isAfterTop ? topSphereGeo : baseSphereGeo, mat);
      mesh.position.copy(pos);
      scene.add(mesh);
      interactiveMeshes.push(mesh);
      pointByUuid.set(mesh.uuid, pt);

      if (isAfterTop) {
        const ringMat = new THREE.MeshBasicMaterial({
          color: 0x34d399,
          side: THREE.DoubleSide,
          transparent: true,
          opacity: 0.7,
        });
        disposables.push(ringMat);
        const halo = new THREE.Mesh(ringGeo, ringMat);
        halo.position.copy(pos);
        halo.lookAt(camera.position);
        scene.add(halo);
      }
    });

    // Query beacon & retrieval trajectory beams
    let queryBeacon: THREE.Mesh | null = null;
    let queryAura: THREE.Mesh | null = null;

    if (projection.query_point) {
      const qPos = new THREE.Vector3(
        projection.query_point.x,
        projection.query_point.y,
        projection.query_point.z
      );

      const qGeo = new THREE.OctahedronGeometry(0.42, 0);
      const qMat = new THREE.MeshStandardMaterial({
        color: 0xffffff,
        emissive: 0x10b981,
        emissiveIntensity: 1.1,
        roughness: 0.15,
        metalness: 0.4,
      });
      const auraGeo = new THREE.SphereGeometry(0.68, 24, 24);
      const auraMat = new THREE.MeshBasicMaterial({
        color: 0x10b981,
        wireframe: true,
        transparent: true,
        opacity: 0.32,
      });
      disposables.push(qGeo, qMat, auraGeo, auraMat);

      queryBeacon = new THREE.Mesh(qGeo, qMat);
      queryBeacon.position.copy(qPos);
      queryAura = new THREE.Mesh(auraGeo, auraMat);
      queryAura.position.copy(qPos);
      scene.add(queryBeacon, queryAura);

      if (showRrfLines) {
        const rrfLineMat = new THREE.LineBasicMaterial({
          color: 0xf59e0b,
          transparent: true,
          opacity: 0.35,
        });
        disposables.push(rrfLineMat);
        beforeChunks.forEach((c) => {
          const target = pointCoords.get(c.chunk_id);
          if (!target) return;
          const lineGeo = new THREE.BufferGeometry().setFromPoints([qPos, target]);
          disposables.push(lineGeo);
          scene.add(new THREE.Line(lineGeo, rrfLineMat));
        });
      }

      if (showRerankLines) {
        const rerankLineMat = new THREE.LineBasicMaterial({
          color: 0x10b981,
          transparent: true,
          opacity: 0.88,
        });
        disposables.push(rerankLineMat);
        afterChunks.forEach((c) => {
          const target = pointCoords.get(c.chunk_id);
          if (!target) return;
          const lineGeo = new THREE.BufferGeometry().setFromPoints([qPos, target]);
          disposables.push(lineGeo);
          scene.add(new THREE.Line(lineGeo, rerankLineMat));
        });
      }
    }

    // Raycasting for mouse + touch interactivity
    const raycaster = new THREE.Raycaster();
    const pointer = new THREE.Vector2(-999, -999);
    let pointerClientX = 0;
    let pointerClientY = 0;
    let pointerDownPos = { x: 0, y: 0 };

    const updatePointerNdc = (clientX: number, clientY: number) => {
      const rect = renderer.domElement.getBoundingClientRect();
      pointer.x = ((clientX - rect.left) / rect.width) * 2 - 1;
      pointer.y = -((clientY - rect.top) / rect.height) * 2 + 1;
      pointerClientX = clientX - rect.left;
      pointerClientY = clientY - rect.top;
    };

    const evaluateHover = () => {
      raycaster.setFromCamera(pointer, camera);
      const hits = raycaster.intersectObjects(interactiveMeshes, false);
      if (hits.length > 0) {
        renderer.domElement.style.cursor = "pointer";
        const pt = pointByUuid.get(hits[0].object.uuid);
        if (pt) {
          const after = afterMap.get(pt.chunk_id);
          setHovered({
            point: pt,
            screenX: pointerClientX,
            screenY: pointerClientY,
            beforeRank: beforeRankMap.get(pt.chunk_id),
            afterRank: after?.rank,
            rerankScore: after?.rerank_score ?? null,
          });
          return;
        }
      }
      renderer.domElement.style.cursor = "grab";
      setHovered(null);
    };

    const onPointerMove = (e: PointerEvent) => {
      updatePointerNdc(e.clientX, e.clientY);
      evaluateHover();
    };

    const onPointerDown = (e: PointerEvent) => {
      pointerDownPos = { x: e.clientX, y: e.clientY };
    };

    const onPointerUp = (e: PointerEvent) => {
      const dist = Math.hypot(e.clientX - pointerDownPos.x, e.clientY - pointerDownPos.y);
      if (dist > 6) return; // ignore orbit drags
      updatePointerNdc(e.clientX, e.clientY);
      raycaster.setFromCamera(pointer, camera);
      const hits = raycaster.intersectObjects(interactiveMeshes, false);
      if (hits.length > 0) {
        const pt = pointByUuid.get(hits[0].object.uuid);
        if (pt) onInspectDoc(pt.doc_id);
      }
    };

    const onTouchMove = (e: TouchEvent) => {
      if (e.touches.length === 1) {
        const t = e.touches[0];
        updatePointerNdc(t.clientX, t.clientY);
        evaluateHover();
      }
    };

    const onPointerLeave = () => {
      pointer.set(-999, -999);
      renderer.domElement.style.cursor = "auto";
      setHovered(null);
    };

    const dom = renderer.domElement;
    dom.addEventListener("pointermove", onPointerMove);
    dom.addEventListener("pointerdown", onPointerDown);
    dom.addEventListener("pointerup", onPointerUp);
    dom.addEventListener("pointerleave", onPointerLeave);
    dom.addEventListener("touchmove", onTouchMove, { passive: true });

    const resizeObserver = new ResizeObserver((entries) => {
      const entry = entries[0];
      if (!entry) return;
      const w = Math.max(entry.contentRect.width, 240);
      const h = Math.max(entry.contentRect.height, 220);
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h);
    });
    resizeObserver.observe(container);

    let rafId = 0;
    const startMs = performance.now();
    const animate = () => {
      rafId = requestAnimationFrame(animate);
      const t = (performance.now() - startMs) * 0.001;
      if (queryBeacon && queryAura) {
        queryBeacon.rotation.y = t * 0.9;
        queryBeacon.rotation.x = Math.sin(t * 0.6) * 0.25;
        const pulse = 1 + Math.sin(t * 2.5) * 0.12;
        queryAura.scale.setScalar(pulse);
        queryAura.rotation.y = -t * 0.4;
      }
      controls.update();
      renderer.render(scene, camera);
    };
    animate();

    return () => {
      cancelAnimationFrame(rafId);
      resizeObserver.disconnect();
      dom.removeEventListener("pointermove", onPointerMove);
      dom.removeEventListener("pointerdown", onPointerDown);
      dom.removeEventListener("pointerup", onPointerUp);
      dom.removeEventListener("pointerleave", onPointerLeave);
      dom.removeEventListener("touchmove", onTouchMove);
      controls.dispose();
      disposables.forEach((d) => d.dispose());
      renderer.dispose();
    };
  }, [projection, activeCategory, showRrfLines, showRerankLines, beforeChunks, afterChunks, beforeRankMap, afterMap, autoRotate, onInspectDoc]);

  const resetCamera = () => {
    if (!cameraRef.current || !controlsRef.current) return;
    cameraRef.current.position.set(11.5, 7.5, 13.5);
    controlsRef.current.target.set(0, 0, 0);
    controlsRef.current.update();
  };

  const categories = useMemo(() => {
    const set = new Set((projection?.points ?? []).map((p) => p.category));
    return Array.from(set).sort();
  }, [projection]);

  return (
    <section className="surface-glass rounded-2xl border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-4 sm:p-5">
      {/* HUD Top Bar */}
      <div className="mb-3 flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-2.5">
          <div className="flex h-8 w-8 items-center justify-center rounded-lg border border-emerald-500/30 bg-emerald-500/10 text-emerald-600 dark:text-emerald-400">
            <Cube size={17} weight="duotone" />
          </div>
          <div>
            <h3 className="text-sm font-semibold text-[var(--text-primary)]">
              3D SVD Semantic Embedding &amp; Rerank Manifold
            </h3>
            <p className="font-mono text-[11px] text-[var(--text-muted)]">
              {projection
                ? `${projection.points.length} chunks · PCA variance ${(
                    projection.explained_variance_ratio.reduce((a, b) => a + b, 0) * 100
                  ).toFixed(1)}% · Drag to orbit, click node to inspect`
                : "Projecting 384-dim vectors into 3D space..."}
            </p>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2 font-mono text-[11px]">
          <button
            type="button"
            onClick={() => setShowRrfLines((v) => !v)}
            className={`cursor-pointer rounded-lg border px-2.5 py-1 transition ${
              showRrfLines
                ? "border-amber-500/40 bg-amber-500/10 text-amber-600 dark:text-amber-400"
                : "border-[var(--border-hairline)] text-[var(--text-muted)]"
            }`}
          >
            Stage-1 RRF
          </button>
          <button
            type="button"
            onClick={() => setShowRerankLines((v) => !v)}
            className={`cursor-pointer rounded-lg border px-2.5 py-1 transition ${
              showRerankLines
                ? "border-emerald-500/40 bg-emerald-500/10 text-emerald-700 dark:text-emerald-400"
                : "border-[var(--border-hairline)] text-[var(--text-muted)]"
            }`}
          >
            Stage-2 Rerank
          </button>
          <button
            type="button"
            onClick={() => setAutoRotate((v) => !v)}
            className="inline-flex cursor-pointer items-center gap-1 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-elevated)] px-2.5 py-1 text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
          >
            {autoRotate ? <Pause size={12} /> : <Play size={12} />}
            {autoRotate ? "Pause" : "Orbit"}
          </button>
          <button
            type="button"
            onClick={resetCamera}
            className="inline-flex cursor-pointer items-center gap-1 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-elevated)] px-2.5 py-1 text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
          >
            <ArrowsClockwise size={12} />
            Reset
          </button>
        </div>
      </div>

      {/* Category Legend Filter */}
      <div className="mb-3 flex flex-wrap items-center gap-1.5 font-mono text-[11px]">
        <span className="inline-flex items-center gap-1 rounded-md border border-emerald-500/30 bg-emerald-500/10 px-2 py-0.5 text-emerald-700 dark:text-emerald-400">
          <Sparkle size={11} weight="fill" />
          Query Beacon
        </span>
        <button
          type="button"
          onClick={() => setActiveCategory("")}
          className={`cursor-pointer rounded-md px-2 py-0.5 transition ${
            activeCategory === ""
              ? "bg-emerald-500 font-semibold text-zinc-950"
              : "border border-[var(--border-hairline)] text-[var(--text-muted)] hover:text-[var(--text-primary)]"
          }`}
        >
          all
        </button>
        {categories.map((cat) => (
          <button
            key={cat}
            type="button"
            onClick={() => setActiveCategory(cat === activeCategory ? "" : cat)}
            className={`inline-flex cursor-pointer items-center gap-1.5 rounded-md px-2 py-0.5 transition ${
              activeCategory === cat
                ? "border border-[var(--border-strong)] bg-[var(--bg-elevated)] font-semibold text-[var(--text-primary)]"
                : "border border-[var(--border-hairline)] text-[var(--text-muted)] hover:text-[var(--text-primary)]"
            }`}
          >
            <span
              className="h-2 w-2 rounded-full"
              style={{ backgroundColor: CATEGORY_COLORS[cat] ?? CATEGORY_COLORS.general }}
            />
            {cat}
          </button>
        ))}
      </div>

      {/* 3D Canvas Viewport */}
      <div
        className={`relative w-full overflow-hidden rounded-xl border border-[var(--border-hairline)] bg-[#07070a] ${heightClass}`}
      >
        {loading && (
          <div className="absolute inset-0 z-10 flex items-center justify-center bg-[#07070a]/75 font-mono text-xs text-zinc-400">
            Computing 3D SVD manifold...
          </div>
        )}

        {webglError ? (
          <div className="flex h-full flex-col items-center justify-center gap-2 p-6 text-center text-sm text-zinc-400">
            <WarningCircle size={24} className="text-amber-400" />
            <p className="font-medium text-zinc-200">3D WebGL View Unavailable</p>
            <p className="max-w-md text-xs">{webglError}</p>
          </div>
        ) : (
          <div ref={containerRef} className="h-full w-full" />
        )}

        {/* Interactive Hover HUD Tooltip */}
        {hovered && (
          <div
            style={{
              left: Math.min(hovered.screenX + 14, 420),
              top: Math.max(hovered.screenY - 12, 12),
            }}
            className="pointer-events-none absolute z-20 max-w-xs rounded-xl border border-zinc-700 bg-zinc-900/95 p-3 text-xs text-zinc-100 shadow-2xl backdrop-blur-md"
          >
            <div className="flex items-center justify-between gap-2">
              <span className="font-mono text-[10px] uppercase tracking-wider text-emerald-400">
                {hovered.point.category}
              </span>
              <span className="font-mono text-[10px] text-zinc-400">
                {hovered.point.chunk_id}
              </span>
            </div>
            <div className="mt-1 font-semibold text-white">{hovered.point.title}</div>
            <div className="text-[11px] text-sky-400">{hovered.point.section}</div>
            {(hovered.beforeRank || hovered.afterRank) && (
              <div className="mt-1.5 flex items-center gap-2 border-t border-zinc-800 pt-1.5 font-mono text-[10px]">
                {hovered.beforeRank && <span className="text-amber-400">RRF #{hovered.beforeRank}</span>}
                {hovered.afterRank && (
                  <span className="text-emerald-400">
                    Rerank #{hovered.afterRank}
                    {hovered.rerankScore !== null && hovered.rerankScore !== undefined
                      ? ` (${hovered.rerankScore.toFixed(2)})`
                      : ""}
                  </span>
                )}
              </div>
            )}
            <div className="mt-1 inline-flex items-center gap-1 font-mono text-[10px] text-zinc-400">
              <Eye size={10} /> Click node to inspect document
            </div>
          </div>
        )}
      </div>
    </section>
  );
}
