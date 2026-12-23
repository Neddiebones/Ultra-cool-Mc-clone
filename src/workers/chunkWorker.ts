import type { SubChunkMeshPayload } from '../core/types';
import { greedyMeshSubChunk } from '../meshing/greedyMesher';
import type { SerializedChunk } from '../world/chunk';
import { generateStarterChunk } from '../world/terrain';

export type WorkerRequest =
  | {
      type: 'generate';
      jobId: number;
      cx: number;
      cz: number;
      seed: number;
    }
  | {
      type: 'mesh';
      jobId: number;
      cx: number;
      cz: number;
      sy: number;
      blocks: Uint16Array;
      lights: Uint8Array;
    };

export type WorkerResponse =
  | {
      type: 'generated';
      jobId: number;
      chunk: SerializedChunk;
    }
  | {
      type: 'meshed';
      jobId: number;
      mesh: SubChunkMeshPayload;
    };

const ctx = self as unknown as DedicatedWorkerGlobalScope;

ctx.onmessage = (event: MessageEvent<WorkerRequest>) => {
  const msg = event.data;
  if (msg.type === 'generate') {
    const chunk = generateStarterChunk(msg.cx, msg.cz, msg.seed);
    const serialized = chunk.serialize(false);
    const transfers = chunk.collectTransferables(serialized);
    const resp: WorkerResponse = {
      type: 'generated',
      jobId: msg.jobId,
      chunk: serialized,
    };
    ctx.postMessage(resp, transfers);
    return;
  }

  if (msg.type === 'mesh') {
    const mesh = greedyMeshSubChunk(msg.cx, msg.cz, msg.sy, msg.blocks, msg.lights);
    const transfers: Transferable[] = [
      mesh.opaqueVertices.buffer,
      mesh.opaqueIndices.buffer,
      mesh.cutoutVertices.buffer,
      mesh.cutoutIndices.buffer,
      mesh.translucentVertices.buffer,
      mesh.translucentIndices.buffer,
    ];
    const resp: WorkerResponse = {
      type: 'meshed',
      jobId: msg.jobId,
      mesh,
    };
    ctx.postMessage(resp, transfers);
  }
};
