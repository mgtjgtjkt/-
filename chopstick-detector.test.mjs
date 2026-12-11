import assert from 'node:assert/strict';
import test from 'node:test';
import {detectChopstickPair} from './chopstick-detector.mjs';

const width=180,height=220;

function frame(){
  const data=new Uint8ClampedArray(width*height*4);
  for(let i=0;i<width*height;i++){
    data[i*4]=220;
    data[i*4+1]=220;
    data[i*4+2]=220;
    data[i*4+3]=255;
  }
  return {data};
}

function drawStick(image,x1,y1,x2,y2,radius=2){
  const steps=Math.ceil(Math.hypot(x2-x1,y2-y1));
  for(let step=0;step<=steps;step++){
    const x=x1+(x2-x1)*step/steps;
    const y=y1+(y2-y1)*step/steps;
    for(let py=Math.floor(y-radius);py<=Math.ceil(y+radius);py++){
      for(let px=Math.floor(x-radius);px<=Math.ceil(x+radius);px++){
        if(px<0||py<0||px>=width||py>=height||Math.hypot(px-x,py-y)>radius)continue;
        const index=(py*width+px)*4;
        image.data[index]=25;
        image.data[index+1]=25;
        image.data[index+2]=25;
      }
    }
  }
}

const hand=Array.from({length:21},(_,index)=>({
  x:.4+(index%5)*.02,
  y:.4+Math.floor(index/5)*.04,
  z:0
}));
hand[4]={x:.43,y:.58,z:0};
hand[8]={x:.45,y:.60,z:0};
hand[12]={x:.47,y:.62,z:0};
hand[16]={x:.45,y:.65,z:0};

test('detects two parallel line candidates near the hand',()=>{
  const image=frame();
  drawStick(image,78,130,148,70);
  drawStick(image,84,136,154,76);

  const result=detectChopstickPair(image,width,height,hand);

  assert.ok(result);
  assert.equal(result.crossing,false);
  assert.equal(result.lines.length,2);
});

test('identifies intersecting line candidates as a crossing',()=>{
  const image=frame();
  drawStick(image,40,145,145,90);
  drawStick(image,40,110,145,145);

  const result=detectChopstickPair(image,width,height,hand);

  assert.ok(result);
  assert.equal(result.crossing,true);
});

test('marks candidate sticks that reach the frame edge',()=>{
  const image=frame();
  drawStick(image,0,85,90,115);
  drawStick(image,0,95,90,125);

  const result=detectChopstickPair(image,width,height,hand);

  assert.ok(result);
  assert.equal(result.touchesFrame,true);
});

test('does not accept background lines without hand landmarks',()=>{
  const image=frame();
  drawStick(image,25,92,170,92);
  drawStick(image,25,108,170,108);

  const result=detectChopstickPair(image,width,height,null);

  assert.equal(result,null);
});

test('rejects line pairs that are near the hand but far from its fingertips',()=>{
  const image=frame();
  drawStick(image,20,70,170,70);
  drawStick(image,20,85,170,85);

  const result=detectChopstickPair(image,width,height,hand);

  assert.equal(result,null);
});

test('returns no pair when the frame has no line candidates',()=>{
  assert.equal(detectChopstickPair(frame(),width,height,hand),null);
});
