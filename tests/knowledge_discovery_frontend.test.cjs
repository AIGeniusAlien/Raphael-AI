const { test } = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const html = fs.readFileSync('static/knowledge.html', 'utf8');
const source = fs.readFileSync('static/knowledge.js', 'utf8');
const turn = () => new Promise(resolve => setImmediate(resolve));

const topics = [
  {id:'pubmed',label:'PubMed',topics:[{id:'cardiology',label:'Cardiology'}]},
  {id:'clinvar',label:'ClinVar',topics:[{id:'hbb',label:'HBB registry research'}]},
  {id:'clinicaltrials',label:'ClinicalTrials.gov',topics:[{id:'gene_therapy',label:'Gene therapy research'}]},
];
const result = {
  provider:'clinicaltrials', specialty:'gene_therapy', indexed:false, clinical_evidence:false,
  notice:'Unreviewed synthetic metadata only.', retrieved_at:'2026-12-31T00:00:00Z',
  records:[{id:'NCT00000001',title:'<img src=x onerror=alert(1)> synthetic',
    url:'https://clinicaltrials.gov/study/NCT00000001',overall_status_reported:'UNKNOWN',
    last_update_post_date_reported:null,has_results_reported:null,metadata_sha256:'0'.repeat(64)}],
  excluded:[],
};
function controller(enabled, reply) {
  const elements = new Map(), calls = [];
  function node(tag) {
    return {
      tag, hidden:false, disabled:false, children:[], dataset:{}, listeners:{}, value:'', textContent:'',
      get firstChild(){return this.children[0];},
      append(...args){for(const child of args)this.appendChild(child);},
      appendChild(child){if(this.tag==='select'&&!this.children.length)this.value=child.value;this.children.push(child);},
      replaceChildren(...args){this.children=[];this.value='';this.textContent='';this.append(...args);},
      setAttribute(){}, addEventListener(name,fn){this.listeners[name]=fn;},
    };
  }
  for(const match of html.matchAll(/<([a-z]+)[^>]*\bid="([^"]+)"[^>]*>/g)){
    const el=node(match[1]);
    el.hidden=/\bhidden(?=\s|>)/.test(match[0]);
    el.disabled=/\bdisabled(?=\s|>)/.test(match[0]);
    elements.set(match[2],el);
  }
  const routes={
    '/api/dev/session':{username:'synthetic',tenant:'demo',role:'clinician'},
    '/api/dev/knowledge/sources':[],
    '/api/dev/knowledge/status':{approved_chunks:0,source_versions_by_status:{},coverage:'None'},
    '/api/dev/knowledge/terms':{terms:[]},
    '/api/dev/knowledge/terms/coverage':{facets:[]},
    '/api/dev/knowledge/discovery/catalog':{enabled,providers:topics,resources:[]},
  };
  const context=vm.createContext({URL,document:{
    getElementById(id){assert.ok(elements.has(id),id);return elements.get(id);},
    createElement:node,createTextNode:value=>({textContent:value}),
  },fetch:async(path,options)=>{
    calls.push({path,options});
    const item=Object.hasOwn(routes,path)?{status:200,data:routes[path]}:await reply(path,options);
    return {status:item.status,ok:item.status===200,json:async()=>item.data};
  }});
  vm.runInContext(source,context);
  return {elements,calls,submit:()=>elements.get('discovery-form').listeners.submit({preventDefault(){}}),
    select:provider=>{const el=elements.get('discovery-provider');el.value=provider;el.listeners.change();}};
}
function texts(node){return [node.textContent,...(node.children||[]).flatMap(texts)];}

test('disabled discovery cannot submit an external request, even programmatically',async()=>{
  const c=controller(false,()=>{throw Error('Unexpected metadata call');});
  await turn();
  assert.equal(c.elements.get('discover').disabled,true);
  c.submit();await turn();
  assert.equal(c.calls.filter(call=>call.options.method==='POST').length,0);
  assert.match(c.elements.get('discovery-status').textContent,/disabled/);
});
test('fixed provider/topic request is bounded and candidate metadata stays text-only',async()=>{
  let resolve;
  const pending=new Promise(done=>{resolve=done;});
  const c=controller(true,(path,options)=>{
    assert.equal(path,'/api/dev/knowledge/discovery/clinicaltrials');
    assert.deepEqual(JSON.parse(options.body),{specialty:'gene_therapy',limit:10});
    return pending;
  });
  await turn();c.select('clinicaltrials');
  assert.equal(c.elements.get('discovery-specialty').value,'gene_therapy');
  c.submit();await turn();
  assert.equal(c.elements.get('discover').disabled,true);
  assert.equal(c.elements.get('discovery-provider').disabled,true);
  c.submit();await turn();
  assert.equal(c.calls.filter(call=>call.options.method==='POST').length,1);
  resolve({status:200,data:result});await turn();
  const display=c.elements.get('discovery-results');
  assert.ok(texts(display).includes(result.records[0].title));
  assert.ok(texts(display).some(text=>text.includes('Results reported: Unknown')));
  assert.ok(texts(display).some(text=>text.includes('Unreviewed metadata candidate')));
  assert.equal(display.children[0].children[1].href,result.records[0].url);
  assert.equal(c.elements.get('discover').disabled,false);
  c.select('clinvar');
  assert.equal(display.children.length,0);
  assert.equal(c.elements.get('discovery-specialty').value,'hbb');
});
test('unexpected clinical-evidence response or revoked session never displays candidates',async()=>{
  for(const response of [{status:200,data:{...result,clinical_evidence:true}},
                         {status:401,data:{detail:'Session revoked.'}}]){
    const c=controller(true,()=>response);
    await turn();c.select('clinicaltrials');c.submit();await turn();
    assert.equal(c.elements.get('discovery-results').children.length,0);
    if(response.status===401){
      assert.equal(c.elements.get('workspace').hidden,true);
      assert.equal(c.elements.get('discover').disabled,true);
    }
  }
});

test('candidate binding is explicit, locks canonical URL, never submits an excerpt, and can be removed',async()=>{
  const candidate={...result,receipt_ttl_seconds:900,records:[{...result.records[0],discovery_receipt:'a'.repeat(43)}]};
  const c=controller(true,()=>({status:200,data:candidate}));
  await turn();c.select('clinicaltrials');c.submit();await turn();
  const row=c.elements.get('discovery-results').children[0];
  const bind=row.children.find(item=>item.textContent==='Bind metadata to authorized excerpt');
  assert.ok(bind);
  assert.equal(c.elements.get('url').value,'');
  c.elements.get('content').value='Unsaved previous excerpt';
  bind.listeners.click();await turn();
  assert.match(c.elements.get('status').textContent,/Clear the previous/);
  assert.equal(c.elements.get('url').value,'');
  c.elements.get('content').value='';
  bind.listeners.click();await turn();
  assert.equal(c.elements.get('url').value,candidate.records[0].url);
  assert.equal(c.elements.get('url').readOnly,true);
  assert.ok(c.elements.get('intake-provenance').textContent.includes('NCT00000001'));
  assert.ok(!c.elements.get('intake-provenance').textContent.includes('a'.repeat(43)));
  assert.equal(c.elements.get('permission').checked,undefined);
  assert.equal(c.elements.get('content').value,'');
  assert.equal(c.calls.filter(call=>call.options.method==='POST').length,1);
  c.elements.get('clear-provenance').listeners.click();
  assert.equal(c.elements.get('url').readOnly,false);
  assert.match(c.elements.get('intake-provenance').textContent,/Manual excerpt/);
});
