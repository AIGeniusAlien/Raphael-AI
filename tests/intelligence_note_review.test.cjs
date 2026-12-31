// Actual documentation orchestration extracted from the browser code.
// All API responses and note text are synthetic; no clinical validation.
const {test}=require('node:test');
const assert=require('node:assert/strict');
const fs=require('node:fs');
const vm=require('node:vm');
const source=fs.readFileSync('static/intelligence.js','utf8');
const start=source.indexOf('  let noteQueue=');
const end=source.indexOf('  const voice=',start);
assert.ok(start>=0&&end>start);
function deferred(){let resolve,reject;const promise=new Promise((a,b)=>{resolve=a;reject=b;});return {promise,resolve,reject};}
function harness(){
 const state={session:11,epoch:3,version:1,dirty:false,structuredDirty:false,noteRevision:0};
 const els=new Map(),calls=[],dialogs=[],stops=[];
 const $=id=>{if(!els.has(id))els.set(id,{value:'',checked:true,disabled:false,replaceChildren(){},append(){}});return els.get(id);};
 $('note').value='Synthetic saved note';$('format').value='SOAP';
 let latest={version:1,format:'SOAP',content:'Synthetic saved note',status:'draft'};
 let handler,accept=true;
 async function api(path,body){
   calls.push({path,body:body&&JSON.parse(JSON.stringify(body))});
   if(handler){const value=handler(path,body);if(value!==undefined)return value;}
   if(path.endsWith('/audit'))return [];
   if(path.endsWith('/approve')){latest={...latest,status:'approved',published_note_id:3};return {version:latest.version,status:'approved'};}
   if(path.endsWith('/notes')){latest={...latest,version:latest.version+1,content:body.content||'Synthetic regenerated draft'};return latest;}
   if(path.endsWith('/segments'))return {stored:true};
   return {patient_id:2,consent:true,segments:[],notes:[latest]};
 }
 const context=vm.createContext({state,$,api,voice:{stop(){stops.push(true);}},node:()=>({}),status:()=>{},documentFields:()=>{},capturedFields:()=>({}),confirm(message){dialogs.push(message);return accept;}});
 const controls=vm.runInContext(source.slice(start,end)+'\n({syncNoteControls,queueNoteWork,loadSession,updateNote,appendSegment,approveReviewedNote})',context);
 return {state,$,calls,dialogs,stops,controls,setHandler(fn){handler=fn;},setAccept(v){accept=v;},setLatest(v){latest=v;}};
}
const flush=()=>new Promise(resolve=>setImmediate(resolve));
test('save and its audit refresh block approval; signoff uses the displayed durable version',async()=>{
 const h=harness(),c=h.controls;await c.loadSession();
 assert.equal(h.$('approve').disabled,false);
 h.state.dirty=true;h.state.noteRevision++;h.$('note').value='Synthetic edited draft';c.syncNoteControls();
 assert.equal(h.$('approve').disabled,true);
 const save=deferred(),audit=deferred();
 const saved={version:2,format:'SOAP',content:'Synthetic edited draft',status:'draft'};
 h.setHandler((path)=>path.endsWith('/notes')?save.promise:path.endsWith('/audit')?audit.promise:undefined);
 const pending=c.queueNoteWork(()=>c.updateNote(true));
 assert.equal(h.$('approve').disabled,true);
 assert.throws(()=>c.queueNoteWork(()=>c.approveReviewedNote()),/Wait/);
 h.setLatest(saved);save.resolve(saved);await flush();
 assert.equal(h.$('note-status').textContent,'Version 2 · draft');
 assert.equal(h.$('approve').disabled,true);
 audit.resolve([]);await pending;h.setHandler(null);
 assert.equal(h.$('approve').disabled,false);
 h.setAccept(false);await c.queueNoteWork(()=>c.approveReviewedNote());
 assert.equal(h.calls.filter(x=>x.path.endsWith('/approve')).length,0);
 h.setAccept(true);await c.queueNoteWork(()=>c.approveReviewedNote());
 assert.deepEqual(h.calls.filter(x=>x.path.endsWith('/approve')).map(x=>x.body),[{expected_version:2}]);
 assert.match(h.$('note-status').textContent,/approved/);
 assert.equal(h.$('approve').disabled,true);
});
test('new edits typed during a save remain unsaved and cannot be approved',async()=>{
 const h=harness(),c=h.controls;await c.loadSession();
 const save=deferred();h.state.dirty=true;h.state.noteRevision++;h.$('note').value='First edit';
 h.setHandler(path=>path.endsWith('/notes')?save.promise:undefined);
 const p=c.queueNoteWork(()=>c.updateNote(true));await flush();
 h.state.noteRevision++;h.state.dirty=true;h.$('note').value='New unsaved edit';
 const saved={version:2,format:'SOAP',content:'First edit',status:'draft'};
 h.setLatest(saved);save.resolve(saved);await p;
 assert.equal(h.$('note').value,'New unsaved edit');
 assert.equal(h.state.dirty,true);
 assert.equal(h.$('approve').disabled,true);
 await assert.rejects(c.queueNoteWork(()=>c.approveReviewedNote()),/Review the current saved draft/);
 assert.equal(h.calls.filter(x=>x.path.endsWith('/approve')).length,0);
});
test('same-session older refresh cannot roll back the displayed review version',async()=>{
 const h=harness(),c=h.controls;const old=deferred();
 h.setHandler(path=>path.endsWith('/11')?old.promise:undefined);
 const first=c.loadSession();await flush();
 h.setHandler(null);h.setLatest({version:2,format:'SOAP',content:'New saved draft',status:'draft'});
 await c.loadSession();
 old.resolve({patient_id:2,consent:true,segments:[],notes:[{version:1,format:'SOAP',content:'Old draft',status:'draft'}]});
 await first;
 assert.equal(h.$('note').value,'New saved draft');
 assert.equal(h.state.version,2);
 assert.equal(h.state.noteReview.version,2);
});
test('unsaved revision is not silently rebased onto another tab’s newer note',async()=>{
 const h=harness(),c=h.controls;await c.loadSession();
 h.state.dirty=true;h.state.noteRevision++;h.$('note').value='Unsaved own edit';
 h.setLatest({version:2,format:'SOAP',content:'Other tab edit',status:'draft'});
 await c.loadSession();
 assert.equal(h.state.version,1);
 assert.equal(h.$('note').value,'Unsaved own edit');
 assert.equal(h.$('approve').disabled,true);
 const writes=[];h.setHandler((path,body)=>{if(path.endsWith('/notes')){writes.push(body.expected_version);throw Error('Note changed; reload before editing.');}});
 await assert.rejects(c.queueNoteWork(()=>c.updateNote(true)),/Note changed/);
 assert.deepEqual(writes,[1]);
 assert.equal(h.$('approve').disabled,true);
});
test('in-flight transcript makes signoff unavailable; queue recovers after a failed request',async()=>{
 const h=harness(),c=h.controls;await c.loadSession();
 const segment=deferred();h.setHandler(path=>path.endsWith('/segments')?segment.promise:undefined);
 const p=c.appendSegment('Synthetic typed segment','manual_synthetic');
 assert.equal(h.$('approve').disabled,true);
 assert.throws(()=>c.queueNoteWork(()=>c.approveReviewedNote()),/Wait/);
 segment.reject(Error('Synthetic transport failure'));await assert.rejects(p,/transport failure/);
 assert.equal(h.$('approve').disabled,true);
 h.setHandler(null);await c.appendSegment('Synthetic retry','manual_synthetic');
 assert.equal(h.state.noteReview.version,2);
 assert.equal(h.$('approve').disabled,false);
});
test('switch during refresh cannot authorize the prior patient note',async()=>{
 const h=harness(),c=h.controls;const held=deferred();
 h.setHandler(path=>path.endsWith('/11')?held.promise:undefined);
 const pending=c.loadSession();h.state.session=12;h.state.epoch++;
 held.resolve({patient_id:2,consent:true,segments:[],notes:[{version:1,format:'SOAP',content:'Old draft',status:'draft'}]});
 await pending;
 assert.equal(h.$('approve').disabled,true);
 await assert.rejects(c.queueNoteWork(()=>c.approveReviewedNote()),/Review the current saved draft/);
});
test('ambiguous approval response never automatically resubmits the reviewed version',async()=>{
 const h=harness(),c=h.controls;await c.loadSession();
 h.setHandler(path=>{if(path.endsWith('/approve'))throw Error('Synthetic network disconnect');});
 await assert.rejects(c.queueNoteWork(()=>c.approveReviewedNote()),/disconnect/);
 assert.equal(h.$('approve').disabled,true);
 await assert.rejects(c.queueNoteWork(()=>c.approveReviewedNote()),/Review the current saved draft/);
 assert.equal(h.calls.filter(x=>x.path.endsWith('/approve')).length,1);
 // An explicit refresh can discover an approval that committed before the
 // browser lost its response. It must not offer a duplicate publication.
 h.setHandler(null);h.setLatest({version:1,format:'SOAP',content:'Synthetic saved note',status:'approved',published_note_id:4});
 await c.loadSession();
 assert.equal(h.$('approve').disabled,true);
 assert.match(h.$('note-status').textContent,/approved/);
});
