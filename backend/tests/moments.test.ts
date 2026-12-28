import { expect, test } from "vitest";
import { moments } from "../src/repositories/moments.js";

function frames(scores:number[]) {
  return scores.map((similarity,i)=>({
    scene_id:"a",video_id:"v",scene_number:0,title:"Demo",
    timestamp_ms:i*1000+500,similarity,start_ms:0,end_ms:6000,
    class_name:null,confidence:null
  }));
}
test("rejects weak results",()=>{
  expect(moments(frames([.1937,.1431,.1404]),20,.23)).toEqual([]);
});
test("separates repeat appearances and orders by best frame",()=>{
  const found=moments(frames([.3,.36,.13,.29,.16,.4]),20,.23);
  expect(found.map(r=>[r.start_ms,r.end_ms,r.timestamp_ms])).toEqual([
    [5000,6000,5500],[0,2000,1500],[3000,4000,3500]
  ]);
});
test("does not cross cuts or large gaps",()=>{
  const rows=frames([.33,.32,.34]);
  rows[1]!.scene_id="b";
  rows[2]!.scene_id="b";
  rows[2]!.timestamp_ms=5500;
  expect(moments(rows,20,.23)).toHaveLength(3);
  expect(moments(rows,1,.23)).toHaveLength(1);
});
