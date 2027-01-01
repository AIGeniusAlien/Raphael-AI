// Controller tests use an explicit DOM double and real shipped page, not a browser.
const {test} = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const {webcrypto} = require('node:crypto');

function element(tag) {
  return {tagName:tag,children:[],dataset:{},hidden:false,disabled:false,value:'',
    _text:'',
    set textContent(value){this._text=String(value);this.children=[];},
    get textContent(){return this._text;},
    set innerHTML(_){throw Error('Untrusted HTML assignment forbidden');},
    appendChild(child){this.children.push(child);return child;},
    replaceChildren(...children){this.children=children;this._text='';if(tag==='select')this.value=children[0]?.value||'';}
  };
}
function allText(el) {return [el.textContent,...el.children.map(allText)].join(' ');}
function allNodes(el) {return [el,...el.children.flatMap(allNodes)];}
function tick() {return new Promise(resolve=>setImmediate(resolve));}
const base='/api/dev/referrals';
const user={id:11,username:'Synthetic clinician',role:'clinician'};
const row={id:39,patient_id:3,sender_id:11,recipient_id:12,specialty:'Consultation',
  status:'pending',direction:'outgoing',allowed_actions:['cancel'],version:1};
const detail={...row,reason:'Literal <img src=x onerror=alert(1)>',result:null,events:[]};
function routes() {
  return {
    'GET /api/dev/session':{data:user},
    'GET /api/dev/patients':{data:[{id:3,name:'Synthetic patient'}]},
    ['GET '+base]:{data:{items:[row],next_before_id:null}},
    ['GET '+base+'/eligible-clinicians/3']:{data:[{id:12,username:'Authorized receiver'}]},
    ['GET '+base+'/39']:{data:detail}
  };
}
async function controller(bindings) {
  const elements=new Map(), docListeners={}, winListeners={}, calls=[];
  const page=fs.readFileSync('static/referrals.html','utf8');
  for (const match of page.matchAll(/<(\w+)[^>]*id="([^"]+)"/g)) elements.set(match[2],element(match[1]));
  const document={hidden:false,getElementById:id=>elements.get(id),createElement:element,
    addEventListener:(name,handler)=>{docListeners[name]=handler;}};
  const context=vm.createContext({document,window:{addEventListener:(name,handler)=>{winListeners[name]=handler;}},
    Uint8Array,crypto:webcrypto,
    fetch:async(path,options)=>{
      const call={path,options};calls.push(call);
      const key=options.method+' '+path;
      assert.ok(Object.hasOwn(bindings,key),'Unexpected request '+key);
      const result=typeof bindings[key]==='function'?await bindings[key](call):bindings[key];
      return {ok:(result.status||200)<400,status:result.status||200,json:async()=>result.data};
    }});
  vm.runInContext(fs.readFileSync('static/referrals.js','utf8'),context);
  await tick();
  return {elements,document,listeners:docListeners,calls};
}

test('clinician worklist chooses eligible recipient, displays text safely, and exposes assigned actions only',async()=>{
  const c=await controller(routes()), $=id=>c.elements.get(id);
  assert.equal($('workspace').hidden,false);
  $('patient').value='3';await $('patient').onchange();
  assert.match(allText($('recipient')),/Authorized receiver/);
  const review=allNodes($('worklist')).find(e=>e.tagName==='button');
  await review.onclick();
  assert.match(allText($('detail')),/Literal <img src=x onerror=alert\(1\)>/);
  assert.ok(allNodes($('detail')).find(e=>e.tagName==='button'&&e.textContent==='Cancel referral'));
  assert.ok(!allNodes($('detail')).find(e=>e.tagName==='button'&&e.textContent==='Accept referral'));
});

test('patient session does not request or show worklist',async()=>{
  const c=await controller({'GET /api/dev/session':{data:{id:3,username:'Patient',role:'patient'}}});
  assert.equal(c.elements.get('workspace').hidden,true);
  assert.equal(c.calls.length,1);
  assert.match(c.elements.get('status').textContent,/Authorization changed/);
});

test('same exact form after failed request preserves idempotency key',async()=>{
  let attempts=0;
  const bindings=routes();
  bindings['POST '+base]=()=>{if (++attempts===1) throw Error('Network fault');return {data:detail};};
  const c=await controller(bindings), $=id=>c.elements.get(id);
  $('patient').value='3';await $('patient').onchange();$('recipient').value='12';
  $('specialty').value='Consultation';$('reason').value='Test reason';
  $('referral-form').onsubmit({preventDefault(){}});
  await tick();
  assert.match($('status').textContent,/Network fault/);
  $('referral-form').onsubmit({preventDefault(){}});
  await tick();
  const posts=c.calls.filter(v=>v.options.method==='POST').map(v=>JSON.parse(v.options.body));
  assert.equal(posts.length,2);assert.equal(posts[0].request_id,posts[1].request_id);
  assert.equal($('reason').value,'');
});

test('visibility reset erases details and rejects late responses',async()=>{
  let finish;
  const bindings=routes();
  bindings['GET '+base+'/39']=()=>new Promise(resolve=>{finish=resolve;});
  const c=await controller(bindings),$=id=>c.elements.get(id);
  const review=allNodes($('worklist')).find(e=>e.tagName==='button');
  const pending=review.onclick();
  await tick();
  c.document.hidden=true;c.listeners.visibilitychange();
  finish({data:detail});await pending;
  assert.equal($('workspace').hidden,true);
  assert.equal($('identity').textContent,'');
  assert.doesNotMatch(allText($('detail')),/Literal/);
  assert.equal($('worklist').children.length,0);
});
