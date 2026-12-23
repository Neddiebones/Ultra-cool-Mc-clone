import {
  Frustum,
  cameraForward,
  cameraRight,
  mat4FromYawPitch,
  mat4Multiply,
  mat4PerspectiveNegOneToOne,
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
import {
  LINE_FRAG_GLSL,
  LINE_VERT_GLSL,
  SKY_FRAG_GLSL,
  SKY_VERT_GLSL,
  VOXEL_FRAG_GLSL,
  VOXEL_VERT_GLSL,
} from './shaders.glsl';

interface GlMeshPart {
  vao: WebGLVertexArrayObject;
  vbo: WebGLBuffer;
  ibo: WebGLBuffer;
  indexCount: number;
}

interface GlSubChunk {
  cx: number;
  cz: number;
  sy: number;
  worldX: number;
  worldY: number;
  worldZ: number;
  opaque: GlMeshPart | null;
  cutout: GlMeshPart | null;
  translucent: GlMeshPart | null;
}

const SELECTION_LINE_VERTS = new Float32Array([
  0, 0, 0, 1, 0, 0,  1, 0, 0, 1, 0, 1,  1, 0, 1, 0, 0, 1,  0, 0, 1, 0, 0, 0,
  0, 1, 0, 1, 1, 0,  1, 1, 0, 1, 1, 1,  1, 1, 1, 0, 1, 1,  0, 1, 1, 0, 1, 0,
  0, 0, 0, 0, 1, 0,  1, 0, 0, 1, 1, 0,  1, 0, 1, 1, 1, 1,  0, 0, 1, 0, 1, 1,
]);

export class WebGL2Renderer implements IRenderer {
  public readonly backend = 'webgl2' as const;
  public readonly adapterName: string;

  private readonly canvas: HTMLCanvasElement;
  private readonly gl: WebGL2RenderingContext;
  private width = 1;
  private height = 1;

  private readonly voxelProg: WebGLProgram;
  private readonly skyProg: WebGLProgram;
  private readonly lineProg: WebGLProgram;

  private readonly skyVao: WebGLVertexArrayObject;
  private readonly lineVao: WebGLVertexArrayObject;
  private readonly lineVbo: WebGLBuffer;

  private readonly albedoTex: WebGLTexture;
  private readonly normalTex: WebGLTexture;
  private readonly ormTex: WebGLTexture;

  private readonly vLoc: Record<string, WebGLUniformLocation | null>;
  private readonly sLoc: Record<string, WebGLUniformLocation | null>;
  private readonly lLoc: Record<string, WebGLUniformLocation | null>;

  private readonly subChunks = new Map<string, GlSubChunk>();
  private readonly projMat = new Float32Array(16);
  private readonly viewMat = new Float32Array(16);
  private readonly vpMat = new Float32Array(16);
  private readonly lineModelMat = new Float32Array(16);
  private readonly lineMvpMat = new Float32Array(16);
  private readonly pointLightPosData = new Float32Array(64);
  private readonly pointLightColorData = new Float32Array(64);
  private readonly frustum = new Frustum();

  constructor(canvas: HTMLCanvasElement, atlas: ProceduralPBRAtlas) {
    this.canvas = canvas;
    const gl = canvas.getContext('webgl2', {
      antialias: false,
      alpha: false,
      depth: true,
      powerPreference: 'high-performance',
    });
    if (!gl) {
      throw new Error('Mineforge requires WebGPU or WebGL2 support in this browser.');
    }
    this.gl = gl;

    const dbg = gl.getExtension('WEBGL_debug_renderer_info');
    this.adapterName = dbg
      ? String(gl.getParameter(dbg.UNMASKED_RENDERER_WEBGL))
      : String(gl.getParameter(gl.RENDERER) || 'WebGL2 Renderer');

    this.voxelProg = this.createProgram(VOXEL_VERT_GLSL, VOXEL_FRAG_GLSL);
    this.skyProg = this.createProgram(SKY_VERT_GLSL, SKY_FRAG_GLSL);
    this.lineProg = this.createProgram(LINE_VERT_GLSL, LINE_FRAG_GLSL);

    this.vLoc = {
      uViewProj: gl.getUniformLocation(this.voxelProg, 'uViewProj'),
      uChunkOrigin: gl.getUniformLocation(this.voxelProg, 'uChunkOrigin'),
      uCamForward: gl.getUniformLocation(this.voxelProg, 'uCamForward'),
      uCameraPos: gl.getUniformLocation(this.voxelProg, 'uCameraPos'),
      uSunDir: gl.getUniformLocation(this.voxelProg, 'uSunDir'),
      uSunColor: gl.getUniformLocation(this.voxelProg, 'uSunColor'),
      uSkyZenith: gl.getUniformLocation(this.voxelProg, 'uSkyZenith'),
      uSkyHorizon: gl.getUniformLocation(this.voxelProg, 'uSkyHorizon'),
      uGroundBounce: gl.getUniformLocation(this.voxelProg, 'uGroundBounce'),
      uFogColor: gl.getUniformLocation(this.voxelProg, 'uFogColor'),
      uFlags: gl.getUniformLocation(this.voxelProg, 'uFlags'),
      uSelectedBlock: gl.getUniformLocation(this.voxelProg, 'uSelectedBlock'),
      uPointLightPos: gl.getUniformLocation(this.voxelProg, 'uPointLightPos'),
      uPointLightColor: gl.getUniformLocation(this.voxelProg, 'uPointLightColor'),
      uAlbedoTex: gl.getUniformLocation(this.voxelProg, 'uAlbedoTex'),
      uNormalTex: gl.getUniformLocation(this.voxelProg, 'uNormalTex'),
      uOrmTex: gl.getUniformLocation(this.voxelProg, 'uOrmTex'),
    };

    this.sLoc = {
      uCamRight: gl.getUniformLocation(this.skyProg, 'uCamRight'),
      uCamUp: gl.getUniformLocation(this.skyProg, 'uCamUp'),
      uCamForward: gl.getUniformLocation(this.skyProg, 'uCamForward'),
      uCameraPos: gl.getUniformLocation(this.skyProg, 'uCameraPos'),
      uSunDir: gl.getUniformLocation(this.skyProg, 'uSunDir'),
      uSunColor: gl.getUniformLocation(this.skyProg, 'uSunColor'),
      uSkyZenith: gl.getUniformLocation(this.skyProg, 'uSkyZenith'),
      uSkyHorizon: gl.getUniformLocation(this.skyProg, 'uSkyHorizon'),
      uGroundBounce: gl.getUniformLocation(this.skyProg, 'uGroundBounce'),
      uFogColor: gl.getUniformLocation(this.skyProg, 'uFogColor'),
    };

    this.lLoc = {
      uMvp: gl.getUniformLocation(this.lineProg, 'uMvp'),
      uColor: gl.getUniformLocation(this.lineProg, 'uColor'),
    };

    this.albedoTex = this.uploadAtlas(atlas, 'albedo', gl.SRGB8_ALPHA8);
    this.normalTex = this.uploadAtlas(atlas, 'normalHeight', gl.RGBA8);
    this.ormTex = this.uploadAtlas(atlas, 'ormEmissive', gl.RGBA8);

    this.skyVao = gl.createVertexArray()!;

    this.lineVao = gl.createVertexArray()!;
    this.lineVbo = gl.createBuffer()!;
    gl.bindVertexArray(this.lineVao);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.lineVbo);
    gl.bufferData(gl.ARRAY_BUFFER, SELECTION_LINE_VERTS, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 12, 0);
    gl.bindVertexArray(null);

    gl.useProgram(this.voxelProg);
    gl.uniform1i(this.vLoc.uAlbedoTex, 0);
    gl.uniform1i(this.vLoc.uNormalTex, 1);
    gl.uniform1i(this.vLoc.uOrmTex, 2);

    gl.frontFace(gl.CCW);
    gl.cullFace(gl.BACK);
    gl.clearColor(0.05, 0.08, 0.14, 1);
  }

  private compileShader(type: number, source: string): WebGLShader {
    const gl = this.gl;
    const shader = gl.createShader(type)!;
    gl.shaderSource(shader, source);
    gl.compileShader(shader);
    if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
      const log = gl.getShaderInfoLog(shader);
      gl.deleteShader(shader);
      throw new Error(`WebGL2 shader compile error: ${log}`);
    }
    return shader;
  }

  private createProgram(vsSource: string, fsSource: string): WebGLProgram {
    const gl = this.gl;
    const vs = this.compileShader(gl.VERTEX_SHADER, vsSource);
    const fs = this.compileShader(gl.FRAGMENT_SHADER, fsSource);
    const prog = gl.createProgram()!;
    gl.attachShader(prog, vs);
    gl.attachShader(prog, fs);
    gl.linkProgram(prog);
    gl.deleteShader(vs);
    gl.deleteShader(fs);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
      const log = gl.getProgramInfoLog(prog);
      gl.deleteProgram(prog);
      throw new Error(`WebGL2 program link error: ${log}`);
    }
    return prog;
  }

  private uploadAtlas(
    atlas: ProceduralPBRAtlas,
    key: 'albedo' | 'normalHeight' | 'ormEmissive',
    internalFormat: number,
  ): WebGLTexture {
    const gl = this.gl;
    const tex = gl.createTexture()!;
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 4);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, 0);

    for (const mip of atlas.mips) {
      gl.texImage2D(
        gl.TEXTURE_2D,
        mip.level,
        internalFormat,
        mip.size,
        mip.size,
        0,
        gl.RGBA,
        gl.UNSIGNED_BYTE,
        mip[key],
      );
    }

    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_BASE_LEVEL, 0);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAX_LEVEL, atlas.mips.length - 1);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);

    const aniso = gl.getExtension('EXT_texture_filter_anisotropic');
    if (aniso) {
      const maxAniso = Math.min(4, gl.getParameter(aniso.MAX_TEXTURE_MAX_ANISOTROPY_EXT));
      gl.texParameterf(gl.TEXTURE_2D, aniso.TEXTURE_MAX_ANISOTROPY_EXT, maxAniso);
    }

    gl.bindTexture(gl.TEXTURE_2D, null);
    return tex;
  }

  public resize(width: number, height: number): void {
    const w = Math.max(1, Math.floor(width));
    const h = Math.max(1, Math.floor(height));
    if (w === this.width && h === this.height) return;
    this.width = w;
    this.height = h;
    this.canvas.width = w;
    this.canvas.height = h;
    this.gl.viewport(0, 0, w, h);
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

  private createMeshPart(vertices: Uint32Array, indices: Uint32Array): GlMeshPart | null {
    if (vertices.length === 0 || indices.length === 0) return null;
    const gl = this.gl;

    const vao = gl.createVertexArray()!;
    const vbo = gl.createBuffer()!;
    const ibo = gl.createBuffer()!;

    gl.bindVertexArray(vao);

    gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
    gl.bufferData(gl.ARRAY_BUFFER, vertices, gl.STATIC_DRAW);

    // Integer vertex attribute unpacking (word0 & word1 as uint32)
    gl.enableVertexAttribArray(0);
    gl.vertexAttribIPointer(0, 1, gl.UNSIGNED_INT, VERTEX_STRIDE_BYTES, 0);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribIPointer(1, 1, gl.UNSIGNED_INT, VERTEX_STRIDE_BYTES, 4);

    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ibo);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, indices, gl.STATIC_DRAW);

    gl.bindVertexArray(null);
    return { vao, vbo, ibo, indexCount: indices.length };
  }

  private destroyPart(part: GlMeshPart | null): void {
    if (!part) return;
    this.gl.deleteVertexArray(part.vao);
    this.gl.deleteBuffer(part.vbo);
    this.gl.deleteBuffer(part.ibo);
  }

  private destroySubChunk(sc: GlSubChunk): void {
    this.destroyPart(sc.opaque);
    this.destroyPart(sc.cutout);
    this.destroyPart(sc.translucent);
  }

  public render(ctx: FrameRenderContext): RenderStats {
    const gl = this.gl;
    gl.viewport(0, 0, this.width, this.height);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);

    const aspect = this.width / Math.max(this.height, 1);
    mat4PerspectiveNegOneToOne(ctx.camera.fovRad, aspect, ctx.camera.near, ctx.camera.far, this.projMat);
    mat4FromYawPitch(
      ctx.camera.x,
      ctx.camera.y,
      ctx.camera.z,
      ctx.camera.yaw,
      ctx.camera.pitch,
      this.viewMat,
    );
    mat4Multiply(this.projMat, this.viewMat, this.vpMat);
    this.frustum.extractFromViewProjection(this.vpMat, false);

    const fwd = cameraForward(ctx.camera.yaw, ctx.camera.pitch);
    const right = cameraRight(ctx.camera.yaw);
    const upX = right.y * fwd.z - right.z * fwd.y;
    const upY = right.z * fwd.x - right.x * fwd.z;
    const upZ = right.x * fwd.y - right.y * fwd.x;
    const tanHalfFov = Math.tan(ctx.camera.fovRad * 0.5);

    let drawCalls = 0;
    let triangles = 0;

    // 1. Atmospheric Sky Dome
    gl.disable(gl.DEPTH_TEST);
    gl.depthMask(false);
    gl.disable(gl.CULL_FACE);
    gl.disable(gl.BLEND);

    gl.useProgram(this.skyProg);
    gl.uniform4f(this.sLoc.uCamRight, right.x, right.y, right.z, aspect);
    gl.uniform4f(this.sLoc.uCamUp, upX, upY, upZ, tanHalfFov);
    gl.uniform4f(this.sLoc.uCamForward, fwd.x, fwd.y, fwd.z, ctx.timeSec);
    gl.uniform4f(this.sLoc.uCameraPos, ctx.camera.x, ctx.camera.y, ctx.camera.z, ctx.camera.underwater ? 1 : 0);
    gl.uniform4f(this.sLoc.uSunDir, ctx.lighting.sunDir[0], ctx.lighting.sunDir[1], ctx.lighting.sunDir[2], ctx.lighting.sunIntensity);
    gl.uniform4f(this.sLoc.uSunColor, ctx.lighting.sunColor[0], ctx.lighting.sunColor[1], ctx.lighting.sunColor[2], ctx.lighting.exposure);
    gl.uniform4f(this.sLoc.uSkyZenith, ctx.lighting.skyZenith[0], ctx.lighting.skyZenith[1], ctx.lighting.skyZenith[2], ctx.lighting.starIntensity);
    gl.uniform4f(this.sLoc.uSkyHorizon, ctx.lighting.skyHorizon[0], ctx.lighting.skyHorizon[1], ctx.lighting.skyHorizon[2], ctx.lighting.fogDensity);
    gl.uniform4f(this.sLoc.uGroundBounce, ctx.lighting.groundBounce[0], ctx.lighting.groundBounce[1], ctx.lighting.groundBounce[2], ctx.quality.renderDistance * CHUNK_SIZE);
    gl.uniform4f(this.sLoc.uFogColor, ctx.lighting.fogColor[0], ctx.lighting.fogColor[1], ctx.lighting.fogColor[2], ctx.breakProgress);

    gl.bindVertexArray(this.skyVao);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    drawCalls++;
    triangles += 1;

    // Frustum culling
    const visibleOpaque: GlSubChunk[] = [];
    const visibleCutout: GlSubChunk[] = [];
    const visibleTranslucent: Array<{ sc: GlSubChunk; distSq: number }> = [];
    let visibleSubChunks = 0;
    let culledSubChunks = 0;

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
      if (sc.opaque) visibleOpaque.push(sc);
      if (sc.cutout) visibleCutout.push(sc);
      if (sc.translucent) {
        const dx = sc.worldX + 8 - ctx.camera.x;
        const dy = sc.worldY + 8 - ctx.camera.y;
        const dz = sc.worldZ + 8 - ctx.camera.z;
        visibleTranslucent.push({ sc, distSq: dx * dx + dy * dy + dz * dz });
      }
    }

    visibleTranslucent.sort((a, b) => b.distSq - a.distSq);

    // Bind PBR textures and shared voxel uniforms
    gl.useProgram(this.voxelProg);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.albedoTex);
    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, this.normalTex);
    gl.activeTexture(gl.TEXTURE2);
    gl.bindTexture(gl.TEXTURE_2D, this.ormTex);

    const lightCount = Math.min(16, ctx.quality.maxPointLights, ctx.pointLights.length);
    this.pointLightPosData.fill(0);
    this.pointLightColorData.fill(0);
    for (let i = 0; i < lightCount; i++) {
      const pl = ctx.pointLights[i];
      const o = i * 4;
      this.pointLightPosData[o] = pl.x;
      this.pointLightPosData[o + 1] = pl.y;
      this.pointLightPosData[o + 2] = pl.z;
      this.pointLightPosData[o + 3] = pl.radius;
      this.pointLightColorData[o] = pl.r;
      this.pointLightColorData[o + 1] = pl.g;
      this.pointLightColorData[o + 2] = pl.b;
      this.pointLightColorData[o + 3] = pl.intensity;
    }

    gl.uniformMatrix4fv(this.vLoc.uViewProj, false, this.vpMat);
    gl.uniform4f(this.vLoc.uCamForward, fwd.x, fwd.y, fwd.z, ctx.timeSec);
    gl.uniform4f(this.vLoc.uCameraPos, ctx.camera.x, ctx.camera.y, ctx.camera.z, ctx.camera.underwater ? 1 : 0);
    gl.uniform4f(this.vLoc.uSunDir, ctx.lighting.sunDir[0], ctx.lighting.sunDir[1], ctx.lighting.sunDir[2], ctx.lighting.sunIntensity);
    gl.uniform4f(this.vLoc.uSunColor, ctx.lighting.sunColor[0], ctx.lighting.sunColor[1], ctx.lighting.sunColor[2], ctx.lighting.exposure);
    gl.uniform4f(this.vLoc.uSkyZenith, ctx.lighting.skyZenith[0], ctx.lighting.skyZenith[1], ctx.lighting.skyZenith[2], ctx.lighting.starIntensity);
    gl.uniform4f(this.vLoc.uSkyHorizon, ctx.lighting.skyHorizon[0], ctx.lighting.skyHorizon[1], ctx.lighting.skyHorizon[2], ctx.lighting.fogDensity);
    gl.uniform4f(this.vLoc.uGroundBounce, ctx.lighting.groundBounce[0], ctx.lighting.groundBounce[1], ctx.lighting.groundBounce[2], ctx.quality.renderDistance * CHUNK_SIZE);
    gl.uniform4f(this.vLoc.uFogColor, ctx.lighting.fogColor[0], ctx.lighting.fogColor[1], ctx.lighting.fogColor[2], ctx.breakProgress);
    gl.uniform4f(
      this.vLoc.uFlags,
      ctx.quality.enableNormalMapping ? 1 : 0,
      ctx.quality.enableSpecularIBL ? 1 : 0,
      ctx.quality.enableFoliageSway ? 1 : 0,
      lightCount,
    );
    if (ctx.selection) {
      gl.uniform4f(
        this.vLoc.uSelectedBlock,
        ctx.selection.blockX,
        ctx.selection.blockY,
        ctx.selection.blockZ,
        ctx.breakProgress,
      );
    } else {
      gl.uniform4f(this.vLoc.uSelectedBlock, 0, -9999, 0, 0);
    }
    gl.uniform4fv(this.vLoc.uPointLightPos, this.pointLightPosData);
    gl.uniform4fv(this.vLoc.uPointLightColor, this.pointLightColorData);

    // 2. Opaque Sub-Chunks
    gl.enable(gl.DEPTH_TEST);
    gl.depthFunc(gl.LESS);
    gl.depthMask(true);
    gl.enable(gl.CULL_FACE);
    gl.disable(gl.BLEND);

    for (const sc of visibleOpaque) {
      const part = sc.opaque!;
      gl.uniform4f(this.vLoc.uChunkOrigin, sc.worldX, sc.worldY, sc.worldZ, 0);
      gl.bindVertexArray(part.vao);
      gl.drawElements(gl.TRIANGLES, part.indexCount, gl.UNSIGNED_INT, 0);
      drawCalls++;
      triangles += part.indexCount / 3;
    }

    // 3. Cutout Sub-Chunks (Leaves)
    if (visibleCutout.length > 0) {
      gl.disable(gl.CULL_FACE);
      for (const sc of visibleCutout) {
        const part = sc.cutout!;
        gl.uniform4f(this.vLoc.uChunkOrigin, sc.worldX, sc.worldY, sc.worldZ, 1);
        gl.bindVertexArray(part.vao);
        gl.drawElements(gl.TRIANGLES, part.indexCount, gl.UNSIGNED_INT, 0);
        drawCalls++;
        triangles += part.indexCount / 3;
      }
    }

    // 4. Translucent Sub-Chunks (Water & Glass)
    if (visibleTranslucent.length > 0) {
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
      gl.depthMask(false);
      gl.disable(gl.CULL_FACE);
      for (const item of visibleTranslucent) {
        const sc = item.sc;
        const part = sc.translucent!;
        gl.uniform4f(this.vLoc.uChunkOrigin, sc.worldX, sc.worldY, sc.worldZ, 2);
        gl.bindVertexArray(part.vao);
        gl.drawElements(gl.TRIANGLES, part.indexCount, gl.UNSIGNED_INT, 0);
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

      gl.useProgram(this.lineProg);
      gl.depthFunc(gl.LEQUAL);
      gl.depthMask(false);
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);

      const bp = ctx.breakProgress;
      gl.uniformMatrix4fv(this.lLoc.uMvp, false, this.lineMvpMat);
      gl.uniform4f(this.lLoc.uColor, 1.0, 1.0 - bp * 0.55, 1.0 - bp * 0.85, 0.9);
      gl.bindVertexArray(this.lineVao);
      gl.drawArrays(gl.LINES, 0, 24);
      drawCalls++;
    }

    gl.bindVertexArray(null);
    gl.depthMask(true);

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
    const gl = this.gl;
    for (const sc of this.subChunks.values()) {
      this.destroySubChunk(sc);
    }
    this.subChunks.clear();
    gl.deleteTexture(this.albedoTex);
    gl.deleteTexture(this.normalTex);
    gl.deleteTexture(this.ormTex);
    gl.deleteVertexArray(this.skyVao);
    gl.deleteVertexArray(this.lineVao);
    gl.deleteBuffer(this.lineVbo);
    gl.deleteProgram(this.voxelProg);
    gl.deleteProgram(this.skyProg);
    gl.deleteProgram(this.lineProg);
  }
}
