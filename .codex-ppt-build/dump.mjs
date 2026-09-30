import { FileBlob, PresentationFile } from '@oai/artifact-tool';
const p=await PresentationFile.importPptx(await FileBlob.load('开题汇报/开题/彭坤鹏_开题报告.pptx'));
for(let i=3;i<24;i++){
 console.log(`\nSLIDE ${i+1}`);
 p.slides.items[i].shapes.items.forEach((s,j)=>{const v=s.text?.toString();if(v?.trim()) console.log(j,JSON.stringify(v));});
}
