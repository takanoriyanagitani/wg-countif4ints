/** @import {Bytes} from "./countif4ints.mjs" */
/** @import {Stat} from "./countif4ints.mjs" */
/** @import {GpuConfig} from "./countif4ints.mjs" */
/** @import {GpuContext} from "./countif4ints.mjs" */
/** @import {Filter} from "./countif4ints.mjs" */
/** @import {IO} from "./countif4ints.mjs" */

import {
  gpuDone,
  gpuInit,
  stat2stdout,
  stdin2buf2filters2stats,
} from "./countif4ints.mjs";

/** @type {string} */
const shader = `

struct Filter {
  lower_bound_inclusive: i32,
  upper_bound_inclusive: i32,
  _pad0: f32,
  _pad1: f32,
}

@group(0) @binding(0) var<storage, read>       input: array<i32>;
@group(0) @binding(1) var<storage, read_write> gcnt: atomic<u32>;
@group(0) @binding(2) var<uniform>             filt: Filter;

var<workgroup> groupCounter: atomic<u32>;

@compute @workgroup_size(32)
fn main(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
){
  if(0u == lid.x){
    atomicStore(&groupCounter, 0u);
  }
  workgroupBarrier();

  let stride: u32 = 1 << 20; // 32768 * 32
  let items: u32 = arrayLength(&input);

  var idx: u32 = gid.x;
  var localCounter: u32 = 0u;

  while(idx < items){
    let x: i32 = input[idx];
    let in_range: bool = filt.lower_bound_inclusive <= x
      && x <= filt.upper_bound_inclusive;
    let inc: u32 = select(0u, 1u, in_range);
    localCounter += inc;
    idx += stride;
  }

  if(0u < localCounter) {
    atomicAdd(&groupCounter, localCounter);
  }

  workgroupBarrier();

  if (0u == lid.x){
    let groupCnt: u32 = atomicLoad(&groupCounter);
    if (0u < groupCnt){
      atomicAdd(&gcnt, groupCnt);
    }
  }
}

`;

/** @type {GpuConfig} */
const cfg = Object.freeze({
  shaderCode: shader,
  isize: 1 << 27,
});

const mainIO = () =>
  Promise.resolve().then((_) => {
    /** @type {Promise<GpuContext>} */
    const pctx = gpuInit(cfg)();
    return pctx;
  }).then((ctx) => {
    return Promise.resolve().then(async (_) => {
      /** @type {GPUDevice} */
      const dev = ctx.device;

      dev.addEventListener("uncapturederror", (ev) => {
        console.error(ev.error.message);
      });

      dev.lost.then(console.info);

      /** @type {Filter[]} */
      const filters = [
        Object.freeze({ lower_bound_inclusive: 2, upper_bound_inclusive: 3 }),
        Object.freeze({ lower_bound_inclusive: 5, upper_bound_inclusive: 7 }),
        Object.freeze({ lower_bound_inclusive: 0, upper_bound_inclusive: 0 }),
        Object.freeze({ lower_bound_inclusive: 1, upper_bound_inclusive: 1 }),
      ];

      /** @type {function(Filter[]): IO<Stat[]>} */
      const filters2stats = stdin2buf2filters2stats(ctx);

      /** @type {IO<Stat[]>} */
      const istats = filters2stats(filters);

      /** @type {Promise<Stat[]>} */
      const pstats = istats();

      /** @type {Stat[]} */
      const stats = await pstats;

      for (const stat of stats) {
        stat2stdout(stat)();
      }
    })
      .finally(() => {
        return gpuDone(ctx)();
      });
  });

mainIO()
  .catch(console.error);
