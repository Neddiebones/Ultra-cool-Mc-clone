import {
  Frustum,
  cameraForward,
  cameraRight,
  mat4FromYawPitch,
  mat4Multiply,
  mat4PerspectiveZeroToOne,
  mat4TranslationScale,
} from '../../core/math';
import {
  CHUNK_SIZE,
  SUBCHUNK_SIZE,
  WORLD_MIN_Y,
  type RenderStats,
  type SubChunkMeshPayload,
} from '../../core/types';
import { VERTEX_STRIDE_BYTES } from '../../meshing/meshFormat';
import type { ProceduralPBRAtlas } from '../atlas';
import type { FrameRenderContext, IRenderer } from '../renderer';
import { LINE_WGSL, SKY_WGSL, VOXEL_WGSL } from './shaders.wgsl';

interface GpuMeshPart {
  vertexBuffer: GPUBuffer;
  indexBuffer: GPUBuffer;
  indexCount: number;
}

interface GpuSubChunk {
  cx: number;
  cz: number;
  sy: number;
  worldX: number;
  worldY: number;
  worldZ: number;
  opaque: GpuMeshPart | null;
  cutout: GpuMeshPart | null;
  translucent: GpuMeshPart | null;
}

const SCENE_UNIFORM_FLOATS = 192; // 768 bytes
const CHUNK_UNIFORM_ALIGN = 256; // WebGPU minUniformBufferOffsetAlignment
const MAX_CHUNK_SLOTS = 2048;

// 12 edges of unit cube [0,1]^3 for crisp block selection wireframe
const SELECTION_LINE_VERTS = new Float32Array([
  0, 0, 0, 1, 0, 0,  1, 0, 0, 1, 0, 1,  1, 0, 1, 0, 0, 1,  0, 0, 1, 0, 0, 0,
  0, 1, 0, 1, 1, 0,  1, 1, 0, 1, 1, 1,  1, 1, 1, 0, 1, 1,  0, 1, 1, 0, 1, 0,
  0, 0, 0, 0, 1, 0,  1, 0, 0, 1, 1, 0,  1, 0, 1, 1, 1, 1,  0, 0, 1, 0, 1, 1,
]);

export class WebGPURenderer implements IRenderer {
  public readonly backend = 'webgpu' as const;
  public readonly adapterName: string;

  private readonly canvas: HTMLCanvasElement;
  private readonly device: GPUDevice;
  private readonly context: GPUCanvasContext;

  private depthTexture: GPUTexture | null = null;
  private width = 1;
  private height = 1;

  private readonly sceneUniformBuffer: GPUBuffer;
  private readonly sceneUniformData = new Float32Array(SCENE_UNIFORM_FLOATS);
  private readonly chunkUniformBuffer: GPUBuffer;
  private readonly chunkUniformScratch = new Float32Array(MAX_CHUNK_SLOTS * (CHUNK_UNIFORM_ALIGN / 4));

  private readonly sceneBindGroup: GPUBindGroup;
  private readonly skyBindGroup: GPUBindGroup;
  private readonly chunkBindGroup: GPUBindGroup;

  private readonly skyPipeline: GPURenderPipeline;
  private readonly opaquePipeline: GPURenderPipeline;
  private readonly cutoutPipeline: GPURenderPipeline;
  private readonly translucentPipeline: GPURenderPipeline;
  private readonly linePipeline: GPURenderPipeline;

  private readonly lineVertexBuffer: GPUBuffer;
  private readonly lineUniformBuffer: GPUBuffer;
  private readonly lineBindGroup: GPUBindGroup;

  private readonly atlasTextures: GPUTexture[] = [];
  private readonly subChunks = new Map<string, GpuSubChunk>();

  private readonly projMat = new Float32Array(16);
  private readonly viewMat = new Float32Array(16);
  private readonly vpMat = new Float32Array(16);
  private readonly lineModelMat = new Float32Array(16);
  private readonly lineMvpMat = new Float32Array(16);
  private readonly frustum = new Frustum();

  private constructor(
    canvas: HTMLCanvasElement,
    device: GPUDevice,
    context: GPUCanvasContext,
    format: GPUTextureFormat,
    adapterName: string,
    atlas: ProceduralPBRAtlas,
  ) {
    this.canvas = canvas;
    this.device = device;
    this.context = context;
    this.adapterName = adapterName;

    // Upload 3-Pass PBR Atlas (Albedo sRGB, Normal+Height linear, ORM+Emissive linear) with mip-safe pyramid
    const albedoTex = this.uploadAtlasTexture(atlas, 'albedo', 'rgba8unorm-srgb');
    const normalTex = this.uploadAtlasTexture(atlas, 'normalHeight', 'rgba8unorm');
    const ormTex = this.uploadAtlasTexture(atlas, 'ormEmissive', 'rgba8unorm');
    this.atlasTextures.push(albedoTex, normalTex, ormTex);

    const atlasSampler = device.createSampler({
      magFilter: 'nearest',
      minFilter: 'linear',
      mipmapFilter: 'linear',
      lodMinClamp: 0,
      lodMaxClamp: atlas.mips.length - 1,
      maxAnisotropy: 4,
    });

    this.sceneUniformBuffer = device.createBuffer({
      size: SCENE_UNIFORM_FLOATS * 4,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    this.chunkUniformBuffer = device.createBuffer({
      size: MAX_CHUNK_SLOTS * CHUNK_UNIFORM_ALIGN,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    const sceneBindLayout = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
        { binding: 2, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
        { binding: 3, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
        { binding: 4, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
      ],
    });

    const chunkBindLayout = device.createBindGroupLayout({
      entries: [
        {
          binding: 0,
          visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT,
          buffer: { type: 'uniform', hasDynamicOffset: true, minBindingSize: 16 },
        },
      ],
    });

    this.sceneBindGroup = device.createBindGroup({
      layout: sceneBindLayout,
      entries: [
        { binding: 0, resource: { buffer: this.sceneUniformBuffer } },
        { binding: 1, resource: atlasSampler },
        { binding: 2, resource: albedoTex.createView() },
        { binding: 3, resource: normalTex.createView() },
        { binding: 4, resource: ormTex.createView() },
      ],
    });

    this.chunkBindGroup = device.createBindGroup({
      layout: chunkBindLayout,
      entries: [
        {
          binding: 0,
          resource: {
            buffer: this.chunkUniformBuffer,
            offset: 0,
            size: 16,
          },
        },
      ],
    });

    // Sky pipeline
    const skyBindLayout = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
      ],
    });
    this.skyBindGroup = device.createBindGroup({
      layout: skyBindLayout,
      entries: [{ binding: 0, resource: { buffer: this.sceneUniformBuffer } }],
    });
    const skyModule = device.createShaderModule({ code: SKY_WGSL });
    this.skyPipeline = device.createRenderPipeline({
      layout: device.createPipelineLayout({ bindGroupLayouts: [skyBindLayout] }),
      vertex: { module: skyModule, entryPoint: 'vs_sky' },
      fragment: { module: skyModule, entryPoint: 'fs_sky', targets: [{ format }] },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
      depthStencil: { format: 'depth24plus', depthWriteEnabled: false, depthCompare: 'always' },
    });

    // Voxel pipelines (Opaque, Cutout, Translucent)
    const voxelModule = device.createShaderModule({ code: VOXEL_WGSL });
    const voxelLayout = device.createPipelineLayout({
      bindGroupLayouts: [sceneBindLayout, chunkBindLayout],
    });

    const vertexBufferLayout: GPUVertexBufferLayout = {
      arrayStride: VERTEX_STRIDE_BYTES,
      attributes: [
        { shaderLocation: 0, offset: 0, format: 'uint32' },
        { shaderLocation: 1, offset: 4, format: 'uint32' },
      ],
    };

    this.opaquePipeline = device.createRenderPipeline({
      layout: voxelLayout,
      vertex: { module: voxelModule, entryPoint: 'vs_main', buffers: [vertexBufferLayout] },
      fragment: { module: voxelModule, entryPoint: 'fs_main', targets: [{ format }] },
      primitive: { topology: 'triangle-list', frontFace: 'ccw', cullMode: 'back' },
      depthStencil: { format: 'depth24plus', depthWriteEnabled: true, depthCompare: 'less' },
    });

    this.cutoutPipeline = device.createRenderPipeline({
      layout: voxelLayout,
      vertex: { module: voxelModule, entryPoint: 'vs_main', buffers: [vertexBufferLayout] },
      fragment: { module: voxelModule, entryPoint: 'fs_main', targets: [{ format }] },
      primitive: { topology: 'triangle-list', frontFace: 'ccw', cullMode: 'none' },
      depthStencil: { format: 'depth24plus', depthWriteEnabled: true, depthCompare: 'less' },
    });

    this.translucentPipeline = device.createRenderPipeline({
      layout: voxelLayout,
      vertex: { module: voxelModule, entryPoint: 'vs_main', buffers: [vertexBufferLayout] },
      fragment: {
        module: voxelModule,
        entryPoint: 'fs_main',
        targets: [
          {
            format,
            blend: {
              color: { srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha', operation: 'add' },
              alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
            },
          },
        ],
      },
      primitive: { topology: 'triangle-list', frontFace: 'ccw', cullMode: 'none' },
      depthStencil: { format: 'depth24plus', depthWriteEnabled: false, depthCompare: 'less' },
    });

    // Selection wireframe pipeline
    const lineBindLayout = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
      ],
    });
    this.lineUniformBuffer = device.createBuffer({
      size: 80, // mat4 (64) + vec4 color (16)
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.lineBindGroup = device.createBindGroup({
      layout: lineBindLayout,
      entries: [{ binding: 0, resource: { buffer: this.lineUniformBuffer } }],
    });
    this.lineVertexBuffer = device.createBuffer({
      size: SELECTION_LINE_VERTS.byteLength,
      usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(this.lineVertexBuffer, 0, SELECTION_LINE_VERTS);

    const lineModule = device.createShaderModule({ code: LINE_WGSL });
    this.linePipeline = device.createRenderPipeline({
      layout: device.createPipelineLayout({ bindGroupLayouts: [lineBindLayout] }),
      vertex: {
        module: lineModule,
        entryPoint: 'vs_line',
        buffers: [{ arrayStride: 12, attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x3' }] }],
      },
      fragment: {
        module: lineModule,
        entryPoint: 'fs_line',
        targets: [
          {
            format,
            blend: {
              color: { srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha', operation: 'add' },
              alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
            },
          },
        ],
      },
      primitive: { topology: 'line-list' },
      depthStencil: { format: 'depth24plus', depthWriteEnabled: false, depthCompare: 'less-equal' },
    });
  }

  public static async tryCreate(
    canvas: HTMLCanvasElement,
    atlas: ProceduralPBRAtlas,
  ): Promise<WebGPURenderer | null> {
    if (!navigator.gpu) return null;
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) return null;

    const device = await adapter.requestDevice();
    const context = canvas.getContext('webgpu');
    if (!context) {
      device.destroy();
      return null;
    }

    const format = navigator.gpu.getPreferredCanvasFormat();
    context.configure({
      device,
      format,
      alphaMode: 'opaque',
    });

    const info = (adapter as GPUAdapter & { info?: { description?: string; vendor?: string; architecture?: string } }).info;
    const adapterName =
      info?.description || [info?.vendor, info?.architecture].filter(Boolean).join(' ') || 'WebGPU Adapter';

    return new WebGPURenderer(canvas, device, context, format, adapterName, atlas);
  }

  private uploadAtlasTexture(
    atlas: ProceduralPBRAtlas,
    key: 'albedo' | 'normalHeight' | 'ormEmissive',
    format: GPUTextureFormat,
  ): GPUTexture {
    const tex = this.device.createTexture({
      size: [atlas.size, atlas.size, 1],
      mipLevelCount: atlas.mips.length,
      format,
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });

    for (const mip of atlas.mips) {
      this.device.queue.writeTexture(
        { texture: tex, mipLevel: mip.level },
        mip[key].buffer as ArrayBuffer,
        { bytesPerRow: mip.size * 4, rowsPerImage: mip.size },
        [mip.size, mip.size, 1],
      );
    }

    return tex;
  }

  public resize(width: number, height: number): void {
    const w = Math.max(1, Math.floor(width));
    const h = Math.max(1, Math.floor(height));
    if (w === this.width && h === this.height && this.depthTexture) return;

    this.width = w;
    this.height = h;
    this.canvas.width = w;
    this.canvas.height = h;

    this.depthTexture?.destroy();
    this.depthTexture = this.device.createTexture({
      size: [w, h, 1],
      format: 'depth24plus',
      usage: GPUTextureUsage.RENDER_ATTACHMENT,
    });
  }

  public uploadSubChunkMesh(mesh: SubChunkMeshPayload): void {
    const key = `${mesh.cx},${mesh.cz},${mesh.sy}`;
    const existing = this.subChunks.get(key);
    if (existing) {
      this.destroySubChunk(existing);
      this.subChunks.delete(key);
    }

    const opaque = this.createMeshPart(mesh.opaqueVertices, mesh.opaqueIndices);
    const cutout = this.createMeshPart(mesh.cutoutVertices, mesh.cutoutIndices);
    const translucent = this.createMeshPart(mesh.translucentVertices, mesh.translucentIndices);

    if (!opaque && !cutout && !translucent) return;

    this.subChunks.set(key, {
      cx: mesh.cx,
      cz: mesh.cz,
      sy: mesh.sy,
      worldX: mesh.cx * CHUNK_SIZE,
      worldY: WORLD_MIN_Y + mesh.sy * SUBCHUNK_SIZE,
      worldZ: mesh.cz * CHUNK_SIZE,
      opaque,
      cutout,
      translucent,
    });
  }

  public unloadChunk(cx: number, cz: number): void {
    for (const [key, sc] of this.subChunks.entries()) {
      if (sc.cx === cx && sc.cz === cz) {
        this.destroySubChunk(sc);
        this.subChunks.delete(key);
      }
    }
  }

  private createMeshPart(vertices: Uint32Array, indices: Uint32Array): GpuMeshPart | null {
    if (vertices.length === 0 || indices.length === 0) return null;

    const vBuf = this.device.createBuffer({
      size: Math.max(16, (vertices.byteLength + 3) & ~3),
      usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
    });
    this.device.queue.writeBuffer(vBuf, 0, vertices.buffer as ArrayBuffer, vertices.byteOffset, vertices.byteLength);

    const iBuf = this.device.createBuffer({
      size: Math.max(16, (indices.byteLength + 3) & ~3),
      usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST,
    });
    this.device.queue.writeBuffer(iBuf, 0, indices.buffer as ArrayBuffer, indices.byteOffset, indices.byteLength);

    return { vertexBuffer: vBuf, indexBuffer: iBuf, indexCount: indices.length };
  }

  private destroySubChunk(sc: GpuSubChunk): void {
    sc.opaque?.vertexBuffer.destroy();
    sc.opaque?.indexBuffer.destroy();
    sc.cutout?.vertexBuffer.destroy();
    sc.cutout?.indexBuffer.destroy();
    sc.translucent?.vertexBuffer.destroy();
    sc.translucent?.indexBuffer.destroy();
  }

  public render(ctx: FrameRenderContext): RenderStats {
    if (!this.depthTexture) {
      this.resize(this.canvas.width || 1, this.canvas.height || 1);
    }

    const aspect = this.width / Math.max(this.height, 1);
    mat4PerspectiveZeroToOne(ctx.camera.fovRad, aspect, ctx.camera.near, ctx.camera.far, this.projMat);
    mat4FromYawPitch(
      ctx.camera.x,
      ctx.camera.y,
      ctx.camera.z,
      ctx.camera.yaw,
      ctx.camera.pitch,
      this.viewMat,
    );
    mat4Multiply(this.projMat, this.viewMat, this.vpMat);
    this.frustum.extractFromViewProjection(this.vpMat, true);

    const fwd = cameraForward(ctx.camera.yaw, ctx.camera.pitch);
    const right = cameraRight(ctx.camera.yaw);
    const upX = right.y * fwd.z - right.z * fwd.y;
    const upY = right.z * fwd.x - right.x * fwd.z;
    const upZ = right.x * fwd.y - right.y * fwd.x;

    // Pack SceneUniforms
    const u = this.sceneUniformData;
    u.set(this.vpMat, 0);
    // camRight
    u[16] = right.x; u[17] = right.y; u[18] = right.z; u[19] = aspect;
    // camUp
    u[20] = upX; u[21] = upY; u[22] = upZ; u[23] = Math.tan(ctx.camera.fovRad * 0.5);
    // camForward
    u[24] = fwd.x; u[25] = fwd.y; u[26] = fwd.z; u[27] = ctx.timeSec;
    // cameraPos
    u[28] = ctx.camera.x; u[29] = ctx.camera.y; u[30] = ctx.camera.z; u[31] = ctx.camera.underwater ? 1 : 0;
    // sunDir
    u[32] = ctx.lighting.sunDir[0]; u[33] = ctx.lighting.sunDir[1]; u[34] = ctx.lighting.sunDir[2]; u[35] = ctx.lighting.sunIntensity;
    // sunColor
    u[36] = ctx.lighting.sunColor[0]; u[37] = ctx.lighting.sunColor[1]; u[38] = ctx.lighting.sunColor[2]; u[39] = ctx.lighting.exposure;
    // skyZenith
    u[40] = ctx.lighting.skyZenith[0]; u[41] = ctx.lighting.skyZenith[1]; u[42] = ctx.lighting.skyZenith[2]; u[43] = ctx.lighting.starIntensity;
    // skyHorizon
    u[44] = ctx.lighting.skyHorizon[0]; u[45] = ctx.lighting.skyHorizon[1]; u[46] = ctx.lighting.skyHorizon[2]; u[47] = ctx.lighting.fogDensity;
    // groundBounce
    u[48] = ctx.lighting.groundBounce[0]; u[49] = ctx.lighting.groundBounce[1]; u[50] = ctx.lighting.groundBounce[2]; u[51] = ctx.quality.renderDistance * CHUNK_SIZE;
    // fogColor
    u[52] = ctx.lighting.fogColor[0]; u[53] = ctx.lighting.fogColor[1]; u[54] = ctx.lighting.fogColor[2]; u[55] = ctx.breakProgress;
    // flags
    const lightCount = Math.min(16, ctx.quality.maxPointLights, ctx.pointLights.length);
    u[56] = ctx.quality.enableNormalMapping ? 1 : 0;
    u[57] = ctx.quality.enableSpecularIBL ? 1 : 0;
    u[58] = ctx.quality.enableFoliageSway ? 1 : 0;
    u[59] = lightCount;
    // selectedBlock
    if (ctx.selection) {
      u[60] = ctx.selection.blockX;
      u[61] = ctx.selection.blockY;
      u[62] = ctx.selection.blockZ;
      u[63] = ctx.breakProgress;
    } else {
      u[60] = 0; u[61] = -9999; u[62] = 0; u[63] = 0;
    }

    for (let i = 0; i < lightCount; i++) {
      const pl = ctx.pointLights[i];
      const po = 64 + i * 4;
      u[po] = pl.x; u[po + 1] = pl.y; u[po + 2] = pl.z; u[po + 3] = pl.radius;
      const co = 128 + i * 4;
      u[co] = pl.r; u[co + 1] = pl.g; u[co + 2] = pl.b; u[co + 3] = pl.intensity;
    }

    this.device.queue.writeBuffer(this.sceneUniformBuffer, 0, u);

    // Frustum culling & dynamic uniform slot packing
    const visibleOpaque: Array<{ sc: GpuSubChunk; slot: number }> = [];
    const visibleCutout: Array<{ sc: GpuSubChunk; slot: number }> = [];
    const visibleTranslucent: Array<{ sc: GpuSubChunk; slot: number; distSq: number }> = [];

    let visibleSubChunks = 0;
    let culledSubChunks = 0;
    let slotIdx = 0;

    for (const sc of this.subChunks.values()) {
      if (
        !this.frustum.intersectsAABB(
          sc.worldX,
          sc.worldY,
          sc.worldZ,
          sc.worldX + SUBCHUNK_SIZE,
          sc.worldY + SUBCHUNK_SIZE,
          sc.worldZ + SUBCHUNK_SIZE,
        )
      ) {
        culledSubChunks++;
        continue;
      }
      visibleSubChunks++;

      const writeSlot = (layerMode: number): number => {
        if (slotIdx >= MAX_CHUNK_SLOTS) return -1;
        const s = slotIdx++;
        const base = s * (CHUNK_UNIFORM_ALIGN / 4);
        this.chunkUniformScratch[base] = sc.worldX;
        this.chunkUniformScratch[base + 1] = sc.worldY;
        this.chunkUniformScratch[base + 2] = sc.worldZ;
        this.chunkUniformScratch[base + 3] = layerMode;
        return s;
      };

      if (sc.opaque) {
        const s = writeSlot(0);
        if (s >= 0) visibleOpaque.push({ sc, slot: s });
      }
      if (sc.cutout) {
        const s = writeSlot(1);
        if (s >= 0) visibleCutout.push({ sc, slot: s });
      }
      if (sc.translucent) {
        const s = writeSlot(2);
        if (s >= 0) {
          const dx = sc.worldX + 8 - ctx.camera.x;
          const dy = sc.worldY + 8 - ctx.camera.y;
          const dz = sc.worldZ + 8 - ctx.camera.z;
          visibleTranslucent.push({ sc, slot: s, distSq: dx * dx + dy * dy + dz * dz });
        }
      }
    }

    if (slotIdx > 0) {
      this.device.queue.writeBuffer(
        this.chunkUniformBuffer,
        0,
        this.chunkUniformScratch.buffer,
        0,
        slotIdx * CHUNK_UNIFORM_ALIGN,
      );
    }

    // Sort translucent chunks back-to-front
    visibleTranslucent.sort((a, b) => b.distSq - a.distSq);

    const encoder = this.device.createCommandEncoder();
    const colorView = this.context.getCurrentTexture().createView();
    const pass = encoder.beginRenderPass({
      colorAttachments: [
        {
          view: colorView,
          clearValue: { r: 0.05, g: 0.08, b: 0.14, a: 1 },
          loadOp: 'clear',
          storeOp: 'store',
        },
      ],
      depthStencilAttachment: {
        view: this.depthTexture!.createView(),
        depthClearValue: 1.0,
        depthLoadOp: 'clear',
        depthStoreOp: 'store',
      },
    });

    let drawCalls = 0;
    let triangles = 0;

    // 1. Atmospheric Sky Dome
    pass.setPipeline(this.skyPipeline);
    pass.setBindGroup(0, this.skyBindGroup);
    pass.draw(3);
    drawCalls++;
    triangles += 1;

    // 2. Opaque Chunks
    pass.setPipeline(this.opaquePipeline);
    pass.setBindGroup(0, this.sceneBindGroup);
    for (const item of visibleOpaque) {
      const part = item.sc.opaque!;
      pass.setBindGroup(1, this.chunkBindGroup, [item.slot * CHUNK_UNIFORM_ALIGN]);
      pass.setVertexBuffer(0, part.vertexBuffer);
      pass.setIndexBuffer(part.indexBuffer, 'uint32');
      pass.drawIndexed(part.indexCount);
      drawCalls++;
      triangles += part.indexCount / 3;
    }

    // 3. Cutout Chunks (Leaves)
    if (visibleCutout.length > 0) {
      pass.setPipeline(this.cutoutPipeline);
      pass.setBindGroup(0, this.sceneBindGroup);
      for (const item of visibleCutout) {
        const part = item.sc.cutout!;
        pass.setBindGroup(1, this.chunkBindGroup, [item.slot * CHUNK_UNIFORM_ALIGN]);
        pass.setVertexBuffer(0, part.vertexBuffer);
        pass.setIndexBuffer(part.indexBuffer, 'uint32');
        pass.drawIndexed(part.indexCount);
        drawCalls++;
        triangles += part.indexCount / 3;
      }
    }

    // 4. Translucent Chunks (Water, Glass)
    if (visibleTranslucent.length > 0) {
      pass.setPipeline(this.translucentPipeline);
      pass.setBindGroup(0, this.sceneBindGroup);
      for (const item of visibleTranslucent) {
        const part = item.sc.translucent!;
        pass.setBindGroup(1, this.chunkBindGroup, [item.slot * CHUNK_UNIFORM_ALIGN]);
        pass.setVertexBuffer(0, part.vertexBuffer);
        pass.setIndexBuffer(part.indexBuffer, 'uint32');
        pass.drawIndexed(part.indexCount);
        drawCalls++;
        triangles += part.indexCount / 3;
      }
    }

    // 5. Targeted Block Wireframe Selection
    if (ctx.selection) {
      const pad = 0.004;
      mat4TranslationScale(
        ctx.selection.blockX - pad,
        ctx.selection.blockY - pad,
        ctx.selection.blockZ - pad,
        1 + pad * 2,
        1 + pad * 2,
        1 + pad * 2,
        this.lineModelMat,
      );
      mat4Multiply(this.vpMat, this.lineModelMat, this.lineMvpMat);
      const lineBuf = new Float32Array(20);
      lineBuf.set(this.lineMvpMat, 0);
      const bp = ctx.breakProgress;
      lineBuf[16] = 1.0;
      lineBuf[17] = 1.0 - bp * 0.55;
      lineBuf[18] = 1.0 - bp * 0.85;
      lineBuf[19] = 0.88;
      this.device.queue.writeBuffer(this.lineUniformBuffer, 0, lineBuf);

      pass.setPipeline(this.linePipeline);
      pass.setBindGroup(0, this.lineBindGroup);
      pass.setVertexBuffer(0, this.lineVertexBuffer);
      pass.draw(24);
      drawCalls++;
    }

    pass.end();
    this.device.queue.submit([encoder.finish()]);

    return {
      backend: this.backend,
      adapterName: this.adapterName,
      fps: ctx.fps,
      frameTimeMs: ctx.frameTimeMs,
      resolutionScale: ctx.resolutionScale,
      canvasWidth: this.width,
      canvasHeight: this.height,
      drawCalls,
      triangles: Math.round(triangles),
      visibleSubChunks,
      culledSubChunks,
      loadedChunks: ctx.loadedChunks,
      activeWorkers: ctx.activeWorkers,
      qualityTier: ctx.quality.tier,
    };
  }

  public dispose(): void {
    for (const sc of this.subChunks.values()) {
      this.destroySubChunk(sc);
    }
    this.subChunks.clear();
    for (const t of this.atlasTextures) t.destroy();
    this.depthTexture?.destroy();
    this.sceneUniformBuffer.destroy();
    this.chunkUniformBuffer.destroy();
    this.lineVertexBuffer.destroy();
    this.lineUniformBuffer.destroy();
    this.device.destroy();
  }
}
