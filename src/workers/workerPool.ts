import type { SubChunkMeshPayload } from '../core/types';
import type { SerializedChunk } from '../world/chunk';
import type { WorkerRequest, WorkerResponse } from './chunkWorker';

interface PendingJob {
  priority: number;
  request: WorkerRequest;
  transfers: Transferable[];
  resolve: (value: unknown) => void;
  reject: (reason?: unknown) => void;
}

interface WorkerSlot {
  worker: Worker;
  busy: boolean;
  currentJob: PendingJob | null;
}

/**
 * Multi-threaded Web Worker pool with priority queue scheduling
 * (nearest chunks & player-edited sub-chunks mesh first) and zero-copy transfers.
 */
export class ChunkWorkerPool {
  private readonly slots: WorkerSlot[] = [];
  private readonly queue: PendingJob[] = [];
  private nextJobId = 1;
  private disposed = false;

  constructor(workerCount?: number) {
    const hw = typeof navigator !== 'undefined' ? navigator.hardwareConcurrency || 4 : 2;
    const count = workerCount ?? Math.max(2, Math.min(6, hw - 1));

    for (let i = 0; i < count; i++) {
      const worker = new Worker(new URL('./chunkWorker.ts', import.meta.url), {
        type: 'module',
      });
      const slot: WorkerSlot = {
        worker,
        busy: false,
        currentJob: null,
      };
      worker.onmessage = (event: MessageEvent<WorkerResponse>) => {
        const job = slot.currentJob;
        slot.busy = false;
        slot.currentJob = null;
        if (job) {
          const data = event.data;
          if (data.type === 'generated') {
            job.resolve(data.chunk);
          } else if (data.type === 'meshed') {
            job.resolve(data.mesh);
          }
        }
        this.pump();
      };
      worker.onerror = (err) => {
        const job = slot.currentJob;
        slot.busy = false;
        slot.currentJob = null;
        if (job) {
          job.reject(err);
        }
        this.pump();
      };
      this.slots.push(slot);
    }
  }

  public get workerCount(): number {
    return this.slots.length;
  }

  public get activeWorkers(): number {
    let n = 0;
    for (const s of this.slots) if (s.busy) n++;
    return n;
  }

  public get queuedJobs(): number {
    return this.queue.length;
  }

  public generateChunk(cx: number, cz: number, seed: number, priority: number): Promise<SerializedChunk> {
    const request: WorkerRequest = {
      type: 'generate',
      jobId: this.nextJobId++,
      cx,
      cz,
      seed,
    };
    return this.enqueue<SerializedChunk>(request, [], priority);
  }

  public meshSubChunk(
    cx: number,
    cz: number,
    sy: number,
    blocks: Uint16Array,
    lights: Uint8Array,
    priority: number,
  ): Promise<SubChunkMeshPayload> {
    const request: WorkerRequest = {
      type: 'mesh',
      jobId: this.nextJobId++,
      cx,
      cz,
      sy,
      blocks,
      lights,
    };
    return this.enqueue<SubChunkMeshPayload>(request, [blocks.buffer, lights.buffer], priority);
  }

  private enqueue<T>(request: WorkerRequest, transfers: Transferable[], priority: number): Promise<T> {
    if (this.disposed) {
      return Promise.reject(new Error('ChunkWorkerPool disposed'));
    }
    return new Promise<T>((resolve, reject) => {
      this.queue.push({
        priority,
        request,
        transfers,
        resolve: resolve as (value: unknown) => void,
        reject,
      });
      this.pump();
    });
  }

  private pump(): void {
    if (this.disposed || this.queue.length === 0) return;

    for (const slot of this.slots) {
      if (slot.busy) continue;
      if (this.queue.length === 0) break;

      // Pick lowest priority number (closest chunk / immediate player block edit)
      let bestIdx = 0;
      let bestPri = this.queue[0].priority;
      for (let i = 1; i < this.queue.length; i++) {
        if (this.queue[i].priority < bestPri) {
          bestPri = this.queue[i].priority;
          bestIdx = i;
        }
      }

      const [job] = this.queue.splice(bestIdx, 1);
      slot.busy = true;
      slot.currentJob = job;
      slot.worker.postMessage(job.request, job.transfers);
    }
  }

  public dispose(): void {
    this.disposed = true;
    for (const slot of this.slots) {
      slot.worker.terminate();
    }
    this.slots.length = 0;
    this.queue.length = 0;
  }
}
