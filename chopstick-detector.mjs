const THETA_COUNT=180;
const MIN_EDGE=100;
const MIN_LINE_LENGTH=30;

function angleDifference(a,b){
  const difference=Math.abs(a-b);
  return Math.min(difference,Math.PI-difference);
}

function makeLineSegment(peak,edges,width,height,diagonal,cosines,sines){
  const cosine=cosines[peak.theta];
  const sine=sines[peak.theta];
  const rho=peak.rho;
  const bins=new Uint8Array(diagonal*2+1);
  for(let i=0;i<edges.count;i++){
    const x=edges.x[i],y=edges.y[i];
    if(Math.abs(x*cosine+y*sine-rho)>2)continue;
    const offset=Math.round(-x*sine+y*cosine)+diagonal;
    if(offset>=0&&offset<bins.length)bins[offset]=1;
  }

  let bestStart=-1,bestEnd=-1,start=-1,last=-1;
  for(let offset=0;offset<bins.length;offset++){
    if(bins[offset]){
      if(start<0)start=offset;
      if(last>=0&&offset-last>5){
        if(last-start>bestEnd-bestStart){bestStart=start;bestEnd=last;}
        start=offset;
      }
      last=offset;
    }
  }
  if(start>=0&&last-start>bestEnd-bestStart){bestStart=start;bestEnd=last;}
  if(bestStart<0||bestEnd-bestStart<MIN_LINE_LENGTH)return null;

  const centerX=rho*cosine,centerY=rho*sine;
  const startT=bestStart-diagonal,endT=bestEnd-diagonal;
  const segment={
    start:{x:centerX-sine*startT,y:centerY+cosine*startT},
    end:{x:centerX-sine*endT,y:centerY+cosine*endT},
    angle:Math.atan2(cosine,-sine),
    length:bestEnd-bestStart,
    votes:peak.votes
  };
  segment.angle=(segment.angle+Math.PI)%Math.PI;
  if(distanceToFingertips(segment,edges.hand,width,height)>14)return null;
  return segment;
}

function distanceToFingertips(segment,hand,width,height){
  return [4,8,12,16].reduce((minimum,index)=>{
    const point={x:hand[index].x*width,y:hand[index].y*height};
    return Math.min(minimum,distanceToSegment(point,segment));
  },Infinity);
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

function pairDistanceToGrip(pair,hand,width,height){
  const upper={x:[4,8,12].reduce((sum,index)=>sum+hand[index].x*width,0)/3,
    y:[4,8,12].reduce((sum,index)=>sum+hand[index].y*height,0)/3};
  const lower={x:(hand[1].x+hand[16].x)*width/2,y:(hand[1].y+hand[16].y)*height/2};
  const direct=Math.max(distanceToSegment(upper,pair.lines[0]),distanceToSegment(lower,pair.lines[1]));
  const swapped=Math.max(distanceToSegment(lower,pair.lines[0]),distanceToSegment(upper,pair.lines[1]));
  return Math.min(direct,swapped);
}

function segmentsIntersect(a,b){
  const cross=(p,q,r)=>(q.x-p.x)*(r.y-p.y)-(q.y-p.y)*(r.x-p.x);
  const first=cross(a.start,a.end,b.start);
  const second=cross(a.start,a.end,b.end);
  const third=cross(b.start,b.end,a.start);
  const fourth=cross(b.start,b.end,a.end);
  return first*second<=0&&third*fourth<=0;
}

function pairLines(lines){
  let best=null,bestScore=-Infinity;
  for(let i=0;i<lines.length;i++){
    for(let j=i+1;j<lines.length;j++){
      const first=lines[i],second=lines[j];
      const angle=angleDifference(first.angle,second.angle);
      const crossing=angle>Math.PI/36&&segmentsIntersect(first,second);
      if(!crossing&&angle>Math.PI/9)continue;
      if(crossing&&angle>Math.PI/3)continue;

      const meanAngle=first.angle+(((second.angle-first.angle+Math.PI*1.5)%Math.PI)-Math.PI/2)/2;
      const normal={x:-Math.sin(meanAngle),y:Math.cos(meanAngle)};
      const midpoint=line=>({x:(line.start.x+line.end.x)/2,y:(line.start.y+line.end.y)/2});
      const firstMid=midpoint(first),secondMid=midpoint(second);
      const separation=Math.abs((secondMid.x-firstMid.x)*normal.x+(secondMid.y-firstMid.y)*normal.y);
      if(!crossing&&(separation<4||separation>26))continue;

      const direction={x:Math.cos(meanAngle),y:Math.sin(meanAngle)};
      const projection=line=>[
        line.start.x*direction.x+line.start.y*direction.y,
        line.end.x*direction.x+line.end.y*direction.y
      ].sort((a,b)=>a-b);
      const firstRange=projection(first),secondRange=projection(second);
      const overlap=Math.min(firstRange[1],secondRange[1])-Math.max(firstRange[0],secondRange[0]);
      if(!crossing&&overlap<20)continue;

      const score=first.votes+second.votes+(first.length+second.length)*.5+
        Math.max(0,overlap)-angle*20-Math.abs(separation-8)*1.5;
      if(score>bestScore){
        bestScore=score;
        best={lines:[first,second],angleDegrees:angle*180/Math.PI,crossing,separation};
      }
    }
  }
  return best;
}

export function detectChopstickPair(imageData,width,height,hand){
  if(!hand||hand.length!==21||width<8||height<8)return null;
  const grayscale=new Uint8Array(width*height);
  const pixels=imageData.data;
  for(let i=0,j=0;i<grayscale.length;i++,j+=4){
    grayscale[i]=(pixels[j]*77+pixels[j+1]*150+pixels[j+2]*29)>>8;
  }

  const edges={x:new Int16Array(width*height),y:new Int16Array(width*height),count:0,hand};
  for(let y=1;y<height-1;y++){
    for(let x=1;x<width-1;x++){
      const i=y*width+x;
      const gx=-grayscale[i-width-1]+grayscale[i-width+1]-2*grayscale[i-1]+
        2*grayscale[i+1]-grayscale[i+width-1]+grayscale[i+width+1];
      const gy=-grayscale[i-width-1]-2*grayscale[i-width]-grayscale[i-width+1]+
        grayscale[i+width-1]+2*grayscale[i+width]+grayscale[i+width+1];
      if(Math.abs(gx)+Math.abs(gy)>=MIN_EDGE){
        const index=edges.count++;
        edges.x[index]=x;
        edges.y[index]=y;
      }
    }
  }
  if(edges.count<40)return null;

  const diagonal=Math.ceil(Math.hypot(width,height));
  const rhoCount=diagonal*2+1;
  const accumulator=new Uint16Array(THETA_COUNT*rhoCount);
  const cosines=new Float32Array(THETA_COUNT);
  const sines=new Float32Array(THETA_COUNT);
  for(let theta=0;theta<THETA_COUNT;theta++){
    const angle=theta*Math.PI/THETA_COUNT;
    cosines[theta]=Math.cos(angle);
    sines[theta]=Math.sin(angle);
  }
  for(let i=0;i<edges.count;i++){
    const x=edges.x[i],y=edges.y[i];
    for(let theta=0;theta<THETA_COUNT;theta++){
      const rho=Math.round(x*cosines[theta]+y*sines[theta])+diagonal;
      accumulator[theta*rhoCount+rho]++;
    }
  }

  const peaks=[];
  for(let theta=0;theta<THETA_COUNT;theta++){
    for(let rhoIndex=0;rhoIndex<rhoCount;rhoIndex++){
      const votes=accumulator[theta*rhoCount+rhoIndex];
      if(votes<MIN_LINE_LENGTH)continue;
      let maximum=true;
      for(let dTheta=-3;dTheta<=3&&maximum;dTheta++){
        for(let dRho=-5;dRho<=5;dRho++){
          if(dTheta===0&&dRho===0)continue;
          const neighborTheta=theta+dTheta,neighborRho=rhoIndex+dRho;
          if(neighborTheta>=0&&neighborTheta<THETA_COUNT&&neighborRho>=0&&neighborRho<rhoCount&&
            accumulator[neighborTheta*rhoCount+neighborRho]>votes){
            maximum=false;
            break;
          }
        }
      }
      if(maximum)peaks.push({theta,rho:rhoIndex-diagonal,votes});
    }
  }
  peaks.sort((a,b)=>b.votes-a.votes);

  const selected=[];
  for(const peak of peaks){
    const duplicate=selected.some(previous=>{
      let thetaDifference=Math.abs(peak.theta-previous.theta);
      let rhoDifference=Math.abs(peak.rho-previous.rho);
      if(thetaDifference>THETA_COUNT/2){
        thetaDifference=THETA_COUNT-thetaDifference;
        rhoDifference=Math.abs(peak.rho+previous.rho);
      }
      return thetaDifference<=7&&rhoDifference<=8;
    });
    if(duplicate)continue;
    selected.push(peak);
    if(selected.length>=40)break;
  }

  const lines=selected.map(peak=>makeLineSegment(peak,edges,width,height,diagonal,cosines,sines))
    .filter(Boolean);
  const pair=pairLines(lines);
  if(!pair||pairDistanceToGrip(pair,hand,width,height)>20)return null;

  const ordered=pair.lines.slice().sort((a,b)=>{
    const first=a.start.x+a.end.x,second=b.start.x+b.end.x;
    return first-second;
  });
  const touchesFrame=ordered.some(line=>[line.start,line.end].some(point=>
    point.x<=3||point.y<=3||point.x>=width-4||point.y>=height-4
  ));
  return {...pair,lines:ordered,touchesFrame,width,height};
}
