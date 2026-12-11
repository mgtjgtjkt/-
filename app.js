import {PROFILES} from './mock-data.js';
import {detectChopstickPair} from './chopstick-detector.mjs';
import {FilesetResolver,HandLandmarker} from 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.21/vision_bundle.mjs';

const $=id=>document.getElementById(id);
const screens=['s-start','s-measure','s-result','s-advice'];
const show=id=>screens.forEach(s=>$(s).hidden=s!==id);
const DURATION=8000;
let last=null,cur=null,landmarker=null,stream=null,raf=0,run=0;

function speak(text){
  if(!$('voice-toggle').checked||!('speechSynthesis' in window))return;
  speechSynthesis.cancel();
  const utterance=new SpeechSynthesisUtterance(text);
  utterance.lang='ja-JP';
  utterance.rate=1.05;
  speechSynthesis.speak(utterance);
}

function distance(a,b){
  return Math.hypot(a.x-b.x,a.y-b.y,a.z-b.z);
}

function clamp(value,min=0,max=100){
  return Math.round(Math.max(min,Math.min(max,value)));
}

function variance(values){
  if(values.length<2)return 0;
  const mean=values.reduce((sum,value)=>sum+value,0)/values.length;
  return values.reduce((sum,value)=>sum+(value-mean)*(value-mean),0)/values.length;
}

async function createLandmarker(){
  if(landmarker)return landmarker;
  const vision=await FilesetResolver.forVisionTasks(
    'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.21/wasm'
  );
  const options={
    baseOptions:{
      modelAssetPath:'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task'
    },
    runningMode:'VIDEO',
    numHands:1,
    minHandDetectionConfidence:.5,
    minHandPresenceConfidence:.5,
    minTrackingConfidence:.5
  };
  try{
    landmarker=await HandLandmarker.createFromOptions(vision,{
      ...options,
      baseOptions:{...options.baseOptions,delegate:'GPU'}
    });
  }catch(error){
    console.warn('GPU model initialization failed; retrying with CPU.',error);
    landmarker=await HandLandmarker.createFromOptions(vision,{
      ...options,
      baseOptions:{...options.baseOptions,delegate:'CPU'}
    });
  }
  return landmarker;
}

async function startCamera(){
  if(!navigator.mediaDevices?.getUserMedia){
    throw new Error('このブラウザではカメラを利用できません。');
  }
  stream=await navigator.mediaDevices.getUserMedia({
    audio:false,
    video:{
      facingMode:{ideal:'environment'},
      width:{ideal:720},
      height:{ideal:880}
    }
  });
  const video=$('camera');
  video.srcObject=stream;
  await video.play();
  return video;
}

function line(context,a,b){
  context.beginPath();
  context.moveTo(a.x,a.y);
  context.lineTo(b.x,b.y);
  context.stroke();
}

function drawLandmarks(context,canvas,landmarks){
  context.clearRect(0,0,canvas.width,canvas.height);
  if(!landmarks)return;

  const bones=[
    [0,1],[1,2],[2,3],[3,4],[0,5],[5,6],[6,7],[7,8],
    [5,9],[9,10],[10,11],[11,12],[9,13],[13,14],[14,15],[15,16],
    [13,17],[17,18],[18,19],[19,20],[0,17]
  ];
  const points=landmarks.map(point=>({x:point.x*canvas.width,y:point.y*canvas.height}));
  context.lineWidth=3;
  context.strokeStyle='#c9d4e2';
  context.fillStyle='#f2f5f7';
  bones.forEach(([a,b])=>line(context,points[a],points[b]));
  points.forEach((point,index)=>{
    context.fillStyle=[4,8,12,16,20].includes(index)?'#f2b705':'#f2f5f7';
    context.beginPath();
    context.arc(point.x,point.y,[4,8,12,16,20].includes(index)?6:4,0,Math.PI*2);
    context.fill();
  });
}

function handFitsFrame(landmarks){
  const margin=.02;
  return landmarks.every(({x,y})=>x>=margin&&x<=1-margin&&y>=margin&&y<=1-margin);
}

function setMeasureMessage(message,warning=false){
  const element=$('measure-msg');
  element.textContent=message;
  element.classList.toggle('warning',warning);
}

function wrapLineAngle(angle){
  while(angle>Math.PI/2)angle-=Math.PI;
  while(angle< -Math.PI/2)angle+=Math.PI;
  return angle;
}

function distanceToSegment(point,segment){
  const dx=segment.end.x-segment.start.x;
  const dy=segment.end.y-segment.start.y;
  const lengthSquared=dx*dx+dy*dy;
  const ratio=lengthSquared?Math.max(0,Math.min(1,
    ((point.x-segment.start.x)*dx+(point.y-segment.start.y)*dy)/lengthSquared
  )):0;
  return Math.hypot(point.x-(segment.start.x+ratio*dx),point.y-(segment.start.y+ratio*dy));
}

function drawChopstickPair(context,canvas,pair){
  context.save();
  context.lineWidth=4;
  context.strokeStyle='#5cc28a';
  context.fillStyle='#5cc28a';
  pair.lines.forEach(segment=>{
    const start={x:segment.start.x*canvas.width/pair.width,y:segment.start.y*canvas.height/pair.height};
    const end={x:segment.end.x*canvas.width/pair.width,y:segment.end.y*canvas.height/pair.height};
    line(context,start,end);
    [start,end].forEach(point=>{
      context.beginPath();
      context.arc(point.x,point.y,4,0,Math.PI*2);
      context.fill();
    });
  });
  context.restore();
}

function analyze(samples,stickSamples=[]){
  if(!samples.length){
    return null;
  }

  let opening=0;
  let support=0;
  let separation=0;
  let position=0;
  const upperTipVariance=[];
  const lowerTipVariance=[];
  const openingValues=[];
  const positionValues=[];

  samples.forEach(hand=>{
    const wrist=hand[0];
    const scale=Math.max(distance(wrist,hand[9]),.02);
    const thumbIndex=distance(hand[4],hand[8])/scale;
    const indexMiddle=distance(hand[8],hand[12])/scale;
    const middleRing=distance(hand[12],hand[16])/scale;
    openingValues.push((thumbIndex+indexMiddle+middleRing)/3);

    const thumbRootSupport=distance(hand[1],hand[16])/scale;
    support+=thumbRootSupport;

    upperTipVariance.push(hand[8].x*hand[8].x+hand[8].y*hand[8].y+hand[12].x*hand[12].x+hand[12].y*hand[12].y);
    lowerTipVariance.push(hand[16].x*hand[16].x+hand[16].y*hand[16].y);
    positionValues.push((hand[8].y+hand[12].y)/2);
  });

  const meanOpening=openingValues.reduce((sum,value)=>sum+value,0)/openingValues.length;
  opening=clamp(45+(meanOpening-.55)*100);

  const meanSupport=support/samples.length;
  support=clamp(55+(meanSupport-.9)*90);

  const upperMovement=variance(upperTipVariance);
  const lowerMovement=variance(lowerTipVariance);
  separation=clamp(85-Math.sqrt(Math.max(lowerMovement-upperMovement*.15,0))*150);

  const meanPosition=positionValues.reduce((sum,value)=>sum+value,0)/positionValues.length;
  position=clamp(100-Math.abs(meanPosition-.33)*170);

  const hasStickSamples=stickSamples.length>=10;
  const crossingCount=stickSamples.filter(sample=>sample.crossing).length;
  const stickCrossing=hasStickSamples&&crossingCount>=stickSamples.length*.5;
  let note='箸2本を十分に検出できず、箸を使う評価は一部含まれていません。手と箸全体を画面内に映して再計測してください。';
  if(hasStickSamples){
    const meanAngle=stickSamples.reduce((sum,sample)=>sum+sample.angleDegrees,0)/stickSamples.length;
    const stickOpening=clamp(100-meanAngle*2.5);
    opening=clamp((opening+stickOpening)/2);
    if(stickCrossing)opening=Math.min(opening,48);

    const angleVarianceA=variance(stickSamples.map(sample=>sample.angleA));
    const angleVarianceB=variance(stickSamples.map(sample=>sample.angleB));
    const stickSeparation=clamp(85-Math.sqrt(Math.max(
      Math.min(angleVarianceA,angleVarianceB)-Math.max(angleVarianceA,angleVarianceB)*.15,0
    ))*150);
    separation=clamp((separation+stickSeparation)/2);

    const gripDistance=stickSamples.reduce((sum,sample)=>sum+sample.gripDistance,0)/stickSamples.length;
    const stickPosition=clamp(100-gripDistance*120);
    position=clamp((position+stickPosition)/2);
    note='箸は画面内の線状物体から推定しています。背景や別の線を誤認する場合があります。';
  }

  if(meanOpening<.42){
    opening=Math.min(opening,48);
  }

  const items=[
    ['上の箸の3本指',opening,opening>=80?'親指・人差し指・中指の形が安定しています':opening>=55?'指先の配置を少し整えましょう':'指が曲がりすぎる可能性があります'],
    ['下の箸の支え（薬指）',support,support>=80?'薬指と親指付け根の支えが安定しています':support>=55?'支えをもう少し固定しましょう':'薬指で下の箸を支える練習が必要です'],
    ['動きの分離',separation,separation>=80?'上の指先を動かし、薬指側を固定できています':separation>=55?'下の箸側の動きを少し減らしましょう':'下の箸まで動いている可能性があります'],
    ['持つ位置',position,position>=80?'表示位置は上から約3分の1付近です':position>=55?'持つ位置を少し上へ調整しましょう':'画面上での持つ位置を確認しましょう']
  ];

  let type,voice,advice;
  const average=(opening+support+separation+position)/4;
  if(stickCrossing){
    type='クロス持ち';
    voice='箸が交差しているようです。下の箸を薬指で支える練習をしよう！';
    advice=PROFILES[0].advice;
  }else if(opening<50&&separation<55){
    type='握り持ち';
    voice='指が曲がって握る形になっています。親指・人差し指・中指で軽く挟む練習をしよう！';
    advice=PROFILES[1].advice;
  }else if(separation<55||support<55){
    type='クロス持ち';
    voice='薬指で下の箸を支え、上の箸だけを動かす練習をしよう！';
    advice=PROFILES[0].advice;
  }else if(average>=78){
    type='正しい持ち方';
    voice='とても良い形です！この調子でゆっくり練習してみよう！';
    advice=PROFILES[2].advice;
  }else{
    type='鉛筆持ち';
    voice='かなり良い形です。人差し指と親指の位置を整えるとさらに安定します！';
    advice=PROFILES[1].advice;
  }

  const score=clamp(Math.round(items.reduce((sum,item)=>sum+item[1],0)/4));
  return {type,score,items,voice,advice,note};
}

function fallbackResult(){
  cur=PROFILES[run%PROFILES.length];
  run++;
  cur={...cur,items:cur.items.map(item=>[...item])};
  cur.note='箸の認識を含むカメラ解析ができなかったため、デモ用の診断を表示しています。';
  cur.voice+='（カメラ解析できないためデモ表示です）';
  showResult(cur);
}

function showResult(profile){
  cur=profile;
  show('s-result');
  $('r-type').textContent=cur.type;
  $('r-voice').textContent='🥢 '+cur.voice;
  $('r-note').textContent=cur.note||'';
  $('r-note').hidden=!cur.note;
  $('r-diff').textContent=last===null?'':(cur.score>=last?`前回より +${cur.score-last}`:`前回より ${cur.score-last}`);
  const color=value=>value>=80?'var(--ok)':value>=60?'var(--yama)':'var(--shu)';
  $('r-items').innerHTML=cur.items.map(([name,value,message])=>`
    <li>
      <span>${name}</span><b>${value}</b>
      <span class="meter"><i style="width:${value}%;background:${color(value)}"></i></span>
      <small>${message}</small>
    </li>`).join('');
  const scoreElement=$('r-score');
  const start=performance.now();
  (function animate(now){
    const progress=Math.min((now-start)/700,1);
    scoreElement.textContent=Math.round(cur.score*progress);
    if(progress<1)raf=requestAnimationFrame(animate);
  })(start);
  last=cur.score;
  speak(`${cur.score}点。${cur.voice}`);
}

async function measure(){
  show('s-measure');
  speechSynthesis?.cancel();
  setMeasureMessage('カメラと手のモデルを準備しています');
  $('bar-fill').style.width='0%';
  const canvas=$('cv');
  const context=canvas.getContext('2d');
  const detectorCanvas=document.createElement('canvas');
  detectorCanvas.width=180;
  detectorCanvas.height=220;
  const detectorContext=detectorCanvas.getContext('2d',{willReadFrequently:true});

  try{
    const video=await startCamera();
    await createLandmarker();
    setMeasureMessage('手と箸2本を画面内に映してね');

    const samples=[];
    const stickSamples=[];
    let lastStickCheck=0,stickPair=null;
    let detectedFrames=0;
    const started=performance.now();
    function frame(now){
      const elapsed=now-started;
      const progress=Math.min(elapsed/DURATION,1);
      $('bar-fill').style.width=`${progress*100}%`;

      const result=landmarker.detectForVideo(video,now);
      const landmarks=result.landmarks?.[0];
      drawLandmarks(context,canvas,landmarks);

      const completeHand=Boolean(landmarks&&handFitsFrame(landmarks));
      const shouldCheckSticks=now-lastStickCheck>=250;
      if(shouldCheckSticks){
        lastStickCheck=now;
        if(landmarks){
          detectorContext.drawImage(video,0,0,detectorCanvas.width,detectorCanvas.height);
          stickPair=detectChopstickPair(
            detectorContext.getImageData(0,0,detectorCanvas.width,detectorCanvas.height),
            detectorCanvas.width,detectorCanvas.height,landmarks
          );
        }else{
          stickPair=null;
        }
      }

      if(landmarks&&completeHand){
        detectedFrames++;
        samples.push(landmarks);
      }
      if(stickPair)drawChopstickPair(context,canvas,stickPair);

      if(!landmarks){
        setMeasureMessage('注意：手が見えていません。手全体と箸2本を画面内に収めてね。',true);
      }else if(!completeHand){
        setMeasureMessage('注意：手が画面端にかかっています。手全体と箸をカメラ枠内に収めてね。',true);
      }else if(!stickPair){
        setMeasureMessage('注意：箸2本を検出できません。手と箸全体を画面内に映してね。',true);
      }else if(stickPair.touchesFrame){
        setMeasureMessage('注意：箸が画面端にかかっています。箸全体をカメラに収めてね。',true);
      }else{
        setMeasureMessage(stickPair.crossing
          ?'箸が交差しているようです。緑の線が箸の候補です。'
          :'箸2本を検出中です。緑の線が箸の候補です。'
        );
        if(completeHand&&shouldCheckSticks){
          const first=stickPair.lines[0],second=stickPair.lines[1];
          const meanAxis=first.angle+wrapLineAngle(second.angle-first.angle)/2;
          const normal={x:-Math.sin(meanAxis),y:Math.cos(meanAxis)};
          const wrist={x:landmarks[0].x*detectorCanvas.width,y:landmarks[0].y*detectorCanvas.height};
          const ordered=stickPair.lines.slice().sort((a,b)=>{
            const midpoint=line=>({x:(line.start.x+line.end.x)/2,y:(line.start.y+line.end.y)/2});
            const pointA=midpoint(a),pointB=midpoint(b);
            return (pointA.x-wrist.x)*normal.x+(pointA.y-wrist.y)*normal.y-
              ((pointB.x-wrist.x)*normal.x+(pointB.y-wrist.y)*normal.y);
          });
          const handAxis=Math.atan2(landmarks[9].y-landmarks[0].y,landmarks[9].x-landmarks[0].x);
          const pinch={
            x:(landmarks[4].x+landmarks[8].x+landmarks[12].x)/3*detectorCanvas.width,
            y:(landmarks[4].y+landmarks[8].y+landmarks[12].y)/3*detectorCanvas.height
          };
          const handScale=Math.max(Math.hypot(
            (landmarks[9].x-landmarks[0].x)*detectorCanvas.width,
            (landmarks[9].y-landmarks[0].y)*detectorCanvas.height
          ),1);
          const gripDistance=ordered.reduce((sum,segment)=>sum+distanceToSegment(pinch,segment),0)/
            (ordered.length*handScale);
          stickSamples.push({
            angleA:wrapLineAngle(ordered[0].angle-handAxis),
            angleB:wrapLineAngle(ordered[1].angle-handAxis),
            angleDegrees:stickPair.angleDegrees,
            crossing:stickPair.crossing,
            gripDistance
          });
        }
      }

      if(progress<1){
        raf=requestAnimationFrame(frame);
      }else{
        stream?.getTracks().forEach(track=>track.stop());
        stream=null;
        if(detectedFrames<10){
          setMeasureMessage('注意：手が十分に映っていません。手全体をカメラの枠内に収めてね。',true);
          setTimeout(fallbackResult,500);
          return;
        }
        const profile=analyze(samples,stickSamples);
        showResult(profile);
      }
    }
    raf=requestAnimationFrame(frame);
  }catch(error){
    console.error(error);
    stream?.getTracks().forEach(track=>track.stop());
    stream=null;
    setMeasureMessage(error.message||'カメラ解析を開始できません');
    setTimeout(fallbackResult,700);
  }
}

function advice(){
  const data=cur.advice;
  show('s-advice');
  $('a-title').textContent=data.title;
  $('a-steps').innerHTML=data.steps.map(step=>`<li>${step}</li>`).join('');
  $('a-tip').textContent='ポイント：'+data.tip;
  speak(`${data.title}。${data.steps.join('。')}`);
}

$('btn-start').onclick=measure;
$('btn-retry').onclick=$('btn-retry2').onclick=measure;
$('btn-advice').onclick=advice;
$('btn-back').onclick=()=>show('s-result');

if('serviceWorker' in navigator){
  navigator.serviceWorker.register('sw.js').catch(error=>console.warn(error));
}
