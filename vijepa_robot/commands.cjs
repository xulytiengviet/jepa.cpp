"use strict";
const cv=require("./deps/CVNSS4.0/assets/cvnss-converter.js");
const bt=require("./deps/BaTrit/src/batrit.cjs");
const commands=Object.freeze([
 ["dừng lại",0],["tiến lên",1],["lùi lại",2],["sang trái",3],["sang phải",4],
 ["dừng ngay",0],["đi tới",1],["đi lùi",2],["qua trái",3],["qua phải",4]
]);
function encode(source){
 if(typeof source!=="string"||source.length>256)throw Error("invalid transcript");
 const cqn=source.normalize("NFC").trim().toLowerCase().replace(/\s+/gu," ").replace(/[.!?]+$/u,"");
 const found=commands.find(x=>x[0]===cqn);
 if(!found)return {source,cqn,valid:false,action:0};
 const cvss=cv.fromCqn(cqn).cvss;
 if(!/^[a-z ]+$/.test(cvss))throw Error("CVSS outside compact ABI");
 const trits=bt.encode("cvss",cvss);
 if(bt.decode("cvss",trits)!==cvss)throw Error("Base27 roundtrip");
 const features=Array(27).fill(0);
 for(let i=0;i<trits.length;i+=3)features[bt.index(trits.slice(i,i+3))]++;
 return {source,cqn,cvss,trits,features:features.map(x=>x/cvss.length),valid:true,action:found[1]};
}
module.exports={encode,commands};
if(require.main===module){
 const args=process.argv.slice(2);
 if(args[0]==="--fixtures")console.log(JSON.stringify(commands.map(x=>encode(x[0]))));
 else console.log(JSON.stringify(encode(args.join(" "))));
}
