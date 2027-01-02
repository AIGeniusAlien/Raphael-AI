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
const counts=(approved=0,pending=0,revoked=0,superseded=0)=>({approved,pending,revoked,superseded});
const inventory={integrity_status:'consistent',approved_chunks:3,source_versions_by_status:counts(3,3),clinical_coverage:false,external_connectors:'not invoked',manual_source_versions_by_status:counts(2),
  providers:topics.map(p=>({...p,topics:p.topics.map(t=>({...t,source_versions_by_status:counts(p.id==='clinvar'?1:0,1),
    approved_efetch_version_sources:p.id==='clinvar'?1:0}))}))};
function controller(enabled, reply, sources=[], inventoryReply=()=>({status:200,data:inventory}),termFixtures={}) {
  const elements = new Map(), calls = [];
  function node(tag) {
    return {
      tag, hidden:false, disabled:false, children:[], dataset:{}, listeners:{}, value:'', textContent:'',
      get firstChild(){return this.children[0];},
      append(...args){for(const child of args)this.appendChild(child);},
      appendChild(child){if(this.tag==='select'&&!this.children.length)this.value=child.value;this.children.push(child);},
      replaceChildren(...args){this.children=[];this.value='';this.textContent='';this.append(...args);},
      querySelectorAll(){return [];}, setAttribute(){}, addEventListener(name,fn){this.listeners[name]=fn;},
    };
  }
  for(const match of html.matchAll(/<([a-z]+)[^>]*\bid="([^"]+)"[^>]*>/g)){
    const el=node(match[1]);
    el.hidden=/\bhidden(?=\s|>)/.test(match[0]);
    el.disabled=/\bdisabled(?=\s|>)/.test(match[0]);
    elements.set(match[2],el);
  }
  const sourceForm=elements.get('source-form');
  sourceForm.reportValidity=()=>true;
  sourceForm.reset=()=>{
    for(const id of ['title','url','org','license','content','source-date','strength'])elements.get(id).value='';
    elements.get('jurisdiction').value='Unspecified';elements.get('source-type').value='manually_supplied_excerpt';
    elements.get('tier').value='D';elements.get('permission').checked=false;
  };
  const routes={
    '/api/dev/session':{username:'synthetic',tenant:'demo',role:'clinician'},
    '/api/dev/knowledge/sources':sources,
    '/api/dev/knowledge/status':{approved_chunks:0,source_versions_by_status:{},coverage:'None'},
    '/api/dev/knowledge/terms':termFixtures.list||{terms:[]},
    '/api/dev/knowledge/terms/coverage':termFixtures.coverage||{facets:[]},
    '/api/dev/knowledge/discovery/catalog':{enabled,providers:topics,resources:[]},
  };
  const context=vm.createContext({URL,TextEncoder,document:{
    getElementById(id){assert.ok(elements.has(id),id);return elements.get(id);},
    createElement:node,createTextNode:value=>({textContent:value}),
  },fetch:async(path,options)=>{
    calls.push({path,options});
    const item=path==='/api/dev/knowledge/discovery/inventory'?await inventoryReply():Object.hasOwn(routes,path)?{status:200,data:routes[path]}:await reply(path,options);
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


test('comparison requires explicit confirmation and submits only the exact linked version and receipt',async()=>{
  const candidate={...result,receipt_ttl_seconds:900,records:[{...result.records[0],discovery_receipt:'a'.repeat(43)}]};
  const linked={id:17,version:2,version_sha256:'b'.repeat(64),status:'approved',title:'Synthetic approved source',
    url:result.records[0].url,discovery_provenance:{provider:'clinicaltrials',record:{id:'NCT00000001',metadata_sha256:'c'.repeat(64)}},
    metadata_monitor:{age_days:90,last_metadata_observed_at:'2026-10-01T00:00:00Z',recheck_due:true,last_outcome:'initial_snapshot_only'}};
  const c=controller(true,(path,options)=>{
    if(path==='/api/dev/knowledge/discovery/clinicaltrials')return {status:200,data:candidate};
    assert.equal(path,'/api/dev/knowledge/sources/17/observations');
    assert.deepEqual(JSON.parse(options.body),{version_sha256:'b'.repeat(64),discovery_receipt:'a'.repeat(43),confirm_quarantine_if_changed:true});
    linked.status='revoked';
    return {status:200,data:{status:'revoked',observation:{outcome:'metadata_changed_quarantined'}}};
  },[linked]);
  await turn();
  assert.ok(texts(c.elements.get('sources')).some(text=>text.includes('recheck due')));
  c.select('clinicaltrials');c.submit();await turn();
  const block=c.elements.get('discovery-results').children[0].children.find(item=>item.tag==='section');
  assert.ok(texts(block).some(text=>text.includes('Metadata fingerprint changed')));
  const button=block.children.find(item=>item.tag==='button');
  const check=block.children.find(item=>item.tag==='label').children[0];
  assert.equal(button.disabled,true);
  button.listeners.click();await turn();
  assert.equal(c.calls.filter(call=>call.options.method==='POST').length,1);
  check.checked=true;check.listeners.change();assert.equal(button.disabled,false);
  button.listeners.click();await turn();
  assert.equal(c.calls.filter(call=>call.options.method==='POST').length,2);
  assert.match(c.elements.get('status').textContent,/revoked from active retrieval/);
  assert.equal(button.disabled,true);
  button.listeners.click();await turn();
  assert.equal(c.calls.filter(call=>call.options.method==='POST').length,2);
});

test('exact PubMed check is version scoped, observation-only and requires separate quarantine confirmation',async()=>{
  const url='https://pubmed.ncbi.nlm.nih.gov/123/';
  const linked={id:23,version:1,version_sha256:'d'.repeat(64),status:'approved',title:'Synthetic PubMed source',
    url,org:'Synthetic',source_type:'fixture',tier:'D',content:'Violet fixture',content_sha256:'e'.repeat(64),
    license_declaration:'Synthetic permission',verification_notice:'No independent verification.',
    discovery_provenance:{provider:'pubmed',topic:'cardiology',retrieved_at:'2026-01-01T00:00:00Z',snapshot_sha256:'f'.repeat(64),
      query:'fixed topic',record:{id:'123',metadata_sha256:'b'.repeat(64)}}};
  const exact={provider:'pubmed',specialty:'cardiology',observation_only:true,indexed:false,clinical_evidence:false,
    notice:'Metadata only; no clinical currency finding.',retrieved_at:'2026-12-31T00:00:00Z',
    records:[{id:'123',url,title:'Synthetic concern',status:'excluded_publication_type_concern',
      publication_types_reported:['Review','Retraction Notice'],publication_type_concerns_reported:['Retraction Notice'],
      metadata_sha256:'c'.repeat(64),discovery_receipt:'a'.repeat(43)}]};
  const descendant=(node,predicate)=>predicate(node)?node:(node.children||[]).map(child=>descendant(child,predicate)).find(Boolean);
  for(const enabled of [false,true]){
    const c=controller(enabled,(path,options)=>{
      if(path==='/api/dev/knowledge/sources/23')return {status:200,data:linked};
      if(path==='/api/dev/knowledge/sources/23/observations'&&options.method!=='POST')
        return {status:200,data:{count:0,observations:[]}};
      if(path==='/api/dev/knowledge/sources/23/pubmed-check'){
        assert.deepEqual(JSON.parse(options.body),{version_sha256:'d'.repeat(64)});
        return {status:200,data:exact};
      }
      assert.equal(path,'/api/dev/knowledge/sources/23/observations');
      assert.deepEqual(JSON.parse(options.body),{version_sha256:'d'.repeat(64),discovery_receipt:'a'.repeat(43),confirm_quarantine_if_changed:true});
      return {status:200,data:{status:'revoked',observation:{outcome:'metadata_changed_quarantined'}}};
    },[linked]);
    await turn();
    const read=descendant(c.elements.get('sources'),el=>el.textContent==='Read excerpt and review');
    read.listeners.click();await turn();
    const detail=c.elements.get('source-detail');
    const check=descendant(detail,el=>el.textContent==='Check this stored PMID');
    assert.ok(check);assert.equal(check.disabled,!enabled);
    check.listeners.click();await turn();
    if(!enabled){assert.equal(c.calls.filter(call=>call.options.method==='POST').length,0);continue;}
    assert.equal(c.calls.filter(call=>call.options.method==='POST').length,1);
    assert.ok(texts(detail).some(text=>text.includes('Publication-type concern reported by PubMed: Retraction Notice')));
    assert.equal(descendant(detail,el=>el.textContent==='Bind metadata to authorized excerpt'),undefined);
    const compare=descendant(detail,el=>el.textContent==='Record metadata comparison');
    assert.equal(compare.disabled,true);
    const block=descendant(detail,el=>el.tag==='section'&&(el.children||[]).some(child=>child.textContent==='Record metadata comparison'));
    const confirmation=block.children.find(el=>el.tag==='label').children[0];
    compare.listeners.click();await turn();
    assert.equal(c.calls.filter(call=>call.options.method==='POST').length,1);
    confirmation.checked=true;confirmation.listeners.change();
    compare.listeners.click();await turn();
    assert.equal(c.calls.filter(call=>call.options.method==='POST').length,2);
    assert.match(c.elements.get('status').textContent,/revoked from active retrieval/);
  }
});

for(const spec of [
  {provider:'clinvar',topic:'hbb',id:'123',url:'https://www.ncbi.nlm.nih.gov/clinvar/variation/123/',
    button:'Check this stored ClinVar variation',metadata:{accession_reported:'VCV000000123.2',review_status:'not_assessed'},
    label:'Accession reported: VCV000000123.2'},
  {provider:'clinvar',topic:'hbb',id:'123',url:'https://www.ncbi.nlm.nih.gov/clinvar/variation/123/',
    button:'Check this stored ClinVar variation',metadata:{accession_reported:'VCV000000123',review_status:'not_assessed',vcv_accession_version_reported:'VCV000000123.2'},
    label:'VCV version from EFetch: VCV000000123.2',enriched:true},
  {provider:'clinicaltrials',topic:'gene_therapy',id:'NCT00000001',url:'https://clinicaltrials.gov/study/NCT00000001',
    button:'Check this stored NCT identifier',metadata:{overall_status_reported:'UNKNOWN',last_update_post_date_reported:null,has_results_reported:null},
    label:'Results reported: Unknown'}
]){
  test('exact '+spec.provider+(spec.enriched?' enriched':'')+' control uses only local version, refuses intake and requires separate comparison',async()=>{
    const linked={id:23,version:1,version_sha256:'d'.repeat(64),status:'approved',title:'Synthetic source',
      url:spec.url,org:'Synthetic',source_type:'fixture',tier:'D',content:'Violet fixture',content_sha256:'e'.repeat(64),
      license_declaration:'Synthetic permission',verification_notice:'No independent verification.',
      discovery_provenance:{provider:spec.provider,topic:spec.topic,retrieved_at:'2026-01-01T00:00:00Z',snapshot_sha256:'f'.repeat(64),
        query:'fixed topic',record:{id:spec.id,metadata_sha256:'b'.repeat(64)}}};
    const exact={provider:spec.provider,specialty:spec.topic,observation_only:true,indexed:false,clinical_evidence:false,
      notice:'Synthetic metadata only.',retrieved_at:'2026-12-31T00:00:00Z',
      records:[{id:spec.id,url:spec.url,title:'Synthetic registry metadata',status:'unreviewed_registry_candidate',
        ...spec.metadata,metadata_sha256:'c'.repeat(64),discovery_receipt:'a'.repeat(43)}]};
    const descendant=(node,predicate)=>predicate(node)?node:(node.children||[]).map(child=>descendant(child,predicate)).find(Boolean);
    for(const enabled of [false,true]){
      let malformed=false;
      const c=controller(enabled,(path,options)=>{
        if(path==='/api/dev/knowledge/sources/23')return {status:200,data:linked};
        if(path==='/api/dev/knowledge/sources/23/observations'&&options.method!=='POST')return {status:200,data:{count:0,observations:[]}};
        if(path==='/api/dev/knowledge/sources/23/registry-check'){
          assert.deepEqual(JSON.parse(options.body),{version_sha256:'d'.repeat(64)});
          return {status:200,data:malformed?{...exact,provider:'pubmed'}:exact};
        }
        assert.equal(path,'/api/dev/knowledge/sources/23/observations');
        assert.deepEqual(JSON.parse(options.body),{version_sha256:'d'.repeat(64),discovery_receipt:'a'.repeat(43),confirm_quarantine_if_changed:true});
        return {status:200,data:{status:'revoked',identity_alias_withdrawals:spec.enriched||spec.provider==='clinicaltrials'?2:0,observation:{outcome:'metadata_changed_quarantined'}}};
      },[linked]);
      await turn();
      const read=descendant(c.elements.get('sources'),el=>el.textContent==='Read excerpt and review');
      read.listeners.click();await turn();
      const detail=c.elements.get('source-detail'), button=descendant(detail,el=>el.textContent===spec.button);
      assert.ok(button);assert.equal(button.disabled,!enabled);
      const posts=()=>c.calls.filter(call=>call.options.method==='POST').length;
      button.listeners.click();await turn();
      if(!enabled){assert.equal(posts(),0);continue;}
      assert.equal(posts(),1);assert.ok(texts(detail).some(text=>text.includes(spec.label)));
      assert.equal(descendant(detail,el=>el.textContent==='Bind metadata to authorized excerpt'),undefined);
      let compare=descendant(detail,el=>el.textContent==='Record metadata comparison');
      assert.equal(compare.disabled,true);
      // A mismatched provider result discards the previous comparison rather than offering a stale receipt.
      malformed=true;button.listeners.click();await turn();
      assert.equal(descendant(detail,el=>el.textContent==='Record metadata comparison'),undefined);
      assert.match(c.elements.get('status').textContent,/Unexpected exact metadata response/);
      malformed=false;button.listeners.click();await turn();
      compare=descendant(detail,el=>el.textContent==='Record metadata comparison');
      const block=descendant(detail,el=>el.tag==='section'&&(el.children||[]).some(child=>child.textContent==='Record metadata comparison'));
      if(spec.enriched)assert.ok(texts(block).some(text=>text.includes('withdraws approved aliases of the same recognized variation')));
      if(spec.provider==='clinicaltrials')assert.ok(texts(block).some(text=>text.includes('withdraws approved aliases of the same recognized NCT record')));
      const confirmation=block.children.find(el=>el.tag==='label').children[0];
      compare.listeners.click();await turn();assert.equal(posts(),3);
      confirmation.checked=true;confirmation.listeners.change();
      compare.listeners.click();await turn();assert.equal(posts(),4);
      assert.match(c.elements.get('status').textContent,/revoked from active retrieval/);
      if(spec.enriched||spec.provider==='clinicaltrials')assert.match(c.elements.get('status').textContent,/2 additional approved versions withdrawn/);
    }
  });
}

test('linked PubMed notice check is separate, exact, observation-only and renders canonical related PMID',async()=>{
  const url='https://pubmed.ncbi.nlm.nih.gov/123/';
  const linked={id:23,version:1,version_sha256:'d'.repeat(64),status:'approved',title:'Synthetic PubMed source',
    url,org:'Synthetic',source_type:'fixture',tier:'D',content:'Violet fixture',content_sha256:'e'.repeat(64),
    license_declaration:'Synthetic permission',verification_notice:'No independent verification.',
    discovery_provenance:{provider:'pubmed',topic:'cardiology',retrieved_at:'2026-01-01T00:00:00Z',snapshot_sha256:'f'.repeat(64),
      query:'fixed topic',record:{id:'123',metadata_sha256:'b'.repeat(64)}}};
  const exact={provider:'pubmed',specialty:'cardiology',observation_only:true,indexed:false,clinical_evidence:false,
    notice:'Reported relationships only; no clearance.',retrieved_at:'2026-12-31T00:00:00Z',
    records:[{id:'123',url,title:'Synthetic metadata',status:'unreviewed_bibliographic_candidate',
      publication_types_reported:['Review'],linked_publication_notices_reported:[
        {relation:'RetractionIn',pmid:'456',url:'https://pubmed.ncbi.nlm.nih.gov/456/'},
        {relation:'ExpressionOfConcernIn',pmid:null,url:null}],
      metadata_sha256:'c'.repeat(64),discovery_receipt:'a'.repeat(43)}]};
  const descendant=(node,predicate)=>predicate(node)?node:(node.children||[]).map(child=>descendant(child,predicate)).find(Boolean);
  for(const enabled of [false,true]){
    let invalid=false;
    const c=controller(enabled,(path,options)=>{
      if(path==='/api/dev/knowledge/sources/23')return {status:200,data:linked};
      if(path==='/api/dev/knowledge/sources/23/observations'&&options.method!=='POST')return {status:200,data:{count:0,observations:[]}};
      if(path==='/api/dev/knowledge/sources/23/pubmed-notices-check'){
        assert.deepEqual(JSON.parse(options.body),{version_sha256:'d'.repeat(64)});
        return {status:200,data:invalid?{...exact,records:[{...exact.records[0],linked_publication_notices_reported:[
          {relation:'RetractionIn',pmid:'456',url:'https://example.invalid/'}]}]}:exact};
      }
      assert.equal(path,'/api/dev/knowledge/sources/23/observations');
      assert.deepEqual(JSON.parse(options.body),{version_sha256:'d'.repeat(64),discovery_receipt:'a'.repeat(43),confirm_quarantine_if_changed:true});
      return {status:200,data:{status:'revoked',identity_alias_withdrawals:2,observation:{outcome:'metadata_changed_quarantined'}}};
    },[linked]);
    await turn();
    descendant(c.elements.get('sources'),el=>el.textContent==='Read excerpt and review').listeners.click();await turn();
    const detail=c.elements.get('source-detail'),check=descendant(detail,el=>el.textContent==='Check linked publication notices');
    assert.ok(descendant(detail,el=>el.textContent==='Check this stored PMID'));
    assert.ok(check);assert.equal(check.disabled,!enabled);
    const posts=()=>c.calls.filter(call=>call.options.method==='POST').length;
    check.listeners.click();await turn();
    if(!enabled){assert.equal(posts(),0);continue;}
    assert.equal(posts(),1);
    assert.ok(texts(detail).some(v=>v.includes('NLM relation: RetractionIn')));
    assert.ok(texts(detail).includes('Related PMID not supplied.'));
    assert.equal(descendant(detail,el=>el.textContent==='Open related PMID 456').href,'https://pubmed.ncbi.nlm.nih.gov/456/');
    assert.equal(descendant(detail,el=>el.textContent==='Bind metadata to authorized excerpt'),undefined);
    invalid=true;check.listeners.click();await turn();
    assert.match(c.elements.get('status').textContent,/Unexpected linked notice metadata/);
    assert.equal(descendant(detail,el=>el.textContent==='Record metadata comparison'),undefined);
    invalid=false;check.listeners.click();await turn();
    const compare=descendant(detail,el=>el.textContent==='Record metadata comparison');
    assert.equal(compare.disabled,true);
    compare.listeners.click();await turn();assert.equal(posts(),3);
    const block=descendant(detail,el=>el.tag==='section'&&(el.children||[]).some(child=>child.textContent==='Record metadata comparison'));
    assert.ok(texts(block).some(text=>text.includes('same PMID at recognized PubMed URLs')));
    const confirmation=block.children.find(el=>el.tag==='label').children[0];
    confirmation.checked=true;confirmation.listeners.change();compare.listeners.click();await turn();
    assert.equal(posts(),4);
    assert.match(c.elements.get('status').textContent,/safety concerns block ordinary reapproval/);
    assert.match(c.elements.get('status').textContent,/2 additional approved versions withdrawn/);
  }
});

test('ClinVar explicit version confirmation is receipt scoped and never submits the excerpt',async()=>{
  const record={id:'123',title:'Synthetic metadata',url:'https://www.ncbi.nlm.nih.gov/clinvar/variation/123/',
    accession_reported:'VCV000000123',metadata_sha256:'0'.repeat(64),discovery_receipt:'a'.repeat(43)};
  const candidate={...result,provider:'clinvar',specialty:'hbb',records:[record],receipt_ttl_seconds:900};
  const enriched={...candidate,records:[{...record,vcv_accession_version_reported:'VCV000000123.2',discovery_receipt:'b'.repeat(43)}]};
  const c=controller(true,(path,options)=>{
    if(path==='/api/dev/knowledge/discovery/clinvar')return {status:200,data:candidate};
    assert.equal(path,'/api/dev/knowledge/discovery/clinvar/version-candidate');
    assert.deepEqual(JSON.parse(options.body),{discovery_receipt:'a'.repeat(43)});
    return {status:200,data:enriched};
  });
  await turn();c.select('clinvar');c.submit();await turn();
  const row=c.elements.get('discovery-results').children[0];
  const version=row.children.find(item=>item.textContent==='Confirm latest VCV version');
  assert.ok(version);
  version.listeners.click();await turn();
  assert.ok(texts(row).some(text=>text.includes('VCV version from EFetch: VCV000000123.2')));
  assert.equal(c.elements.get('url').value,'');
  const output=row.children.at(-1);
  const bind=output.children.find(item=>item.textContent==='Bind version-confirmed metadata to authorized excerpt');
  bind.listeners.click();await turn();
  assert.match(c.elements.get('intake-provenance').textContent,/VCV000000123\.2/);
  assert.equal(c.elements.get('url').value,record.url);
  assert.equal(c.elements.get('permission').checked,undefined);
  assert.equal(c.calls.filter(call=>call.options.method==='POST').length,2);
});

test('ClinVar version response fails closed on mismatched accession or stale topic',async()=>{
  const record={id:'123',title:'Synthetic metadata',url:'https://www.ncbi.nlm.nih.gov/clinvar/variation/123/',
    accession_reported:'VCV000000123',metadata_sha256:'0'.repeat(64),discovery_receipt:'a'.repeat(43)};
  const candidate={...result,provider:'clinvar',specialty:'hbb',records:[record],receipt_ttl_seconds:900};
  for(const stale of [false,true]){
    let resolve;
    const pending=new Promise(done=>{resolve=done;});
    const c=controller(true,(path)=>path.endsWith('/clinvar')?{status:200,data:candidate}:pending);
    await turn();c.select('clinvar');c.submit();await turn();
    const row=c.elements.get('discovery-results').children[0];
    const version=row.children.find(item=>item.textContent==='Confirm latest VCV version');
    version.listeners.click();await turn();
    if(stale)c.select('clinicaltrials');
    resolve({status:200,data:{...candidate,records:[{...record,vcv_accession_version_reported:stale?'VCV000000123.2':'VCV000000456.2'}]}});
    await turn();
    assert.ok(!texts(row).some(text=>text==='Bind version-confirmed metadata to authorized excerpt'));
    assert.equal(c.elements.get('url').value,'');
    if(!stale)assert.match(c.elements.get('status').textContent,/Unexpected ClinVar version response/);
  }
});

const concernSource={
  id:31,version:1,version_sha256:'a'.repeat(64),status:'revoked',title:'Synthetic held source',
  url:'https://pubmed.ncbi.nlm.nih.gov/123/',org:'Synthetic',source_type:'fixture',tier:'D',content:'Violet fixture',
  content_sha256:'b'.repeat(64),license_declaration:'Synthetic permission',verification_notice:'No independent verification.',
};
const concern={observation_id:19,source_id:31,source_version:1,version_sha256:'a'.repeat(64),
  snapshot_sha256:'c'.repeat(64),observed_at:'2026-12-31T00:00:00Z',recorded_by_username:'recorder',
  record:{id:'123',linked_publication_notices_reported:[{relation:'RetractionIn',pmid:'456'}]},
  reviews:[],can_review:true,reviewed_by_current_account:false};
const descendant=(node,predicate)=>predicate(node)?node:(node.children||[]).map(child=>descendant(child,predicate)).find(Boolean);
const withHold=(source,entry)=>({...source,safety_hold:{hold_active:true,clearance_available:false,concerns:[entry]}});

test('recorded PubMed hold is displayed across replacement versions and blocks ordinary approval',async()=>{
  const replacement={...concernSource,id:32,version:2,status:'pending',version_sha256:'d'.repeat(64)};
  const c=controller(false,(path)=>{
    if(path==='/api/dev/knowledge/sources/32')return {status:200,data:withHold(replacement,concern)};
    assert.equal(path,'/api/dev/knowledge/sources/31');
    return {status:200,data:withHold(concernSource,{...concern,can_review:false})};
  },[replacement,concernSource]);
  await turn();
  c.elements.get('sources').children[0].children.find(el=>el.tag==='button').listeners.click();await turn();
  const detail=c.elements.get('source-detail');
  assert.ok(texts(detail).some(text=>text.includes('Ordinary approval is blocked')));
  assert.equal(descendant(detail,el=>el.textContent==='Approve this version for local retrieval'),undefined);
  assert.equal(descendant(detail,el=>el.textContent==='Record independent-account review'),undefined);
  descendant(detail,el=>el.textContent==='Open the exact quarantined version').listeners.click();await turn();
  assert.ok(texts(detail).some(text=>text.includes('A separate eligible clinician account is required')));
  assert.equal(descendant(detail,el=>el.textContent==='Record independent-account review'),undefined);
  assert.equal(c.calls.filter(call=>call.options.method==='POST').length,0);
});

test('separate clinician review binds both hashes and disposition, never clearance or approval',async()=>{
  let reviewed=false;
  const review={disposition:'further_authorized_review_needed',reviewed_by_username:'reviewer',reviewed_at:'2026-12-31T01:00:00Z'};
  const c=controller(false,(path,options)=>{
    if(path==='/api/dev/knowledge/sources/31')return {status:200,data:withHold(concernSource,reviewed?
      {...concern,reviews:[review],can_review:false,reviewed_by_current_account:true}:concern)};
    assert.equal(path,'/api/dev/knowledge/sources/31/concerns/19/reviews');
    assert.deepEqual(JSON.parse(options.body),{version_sha256:'a'.repeat(64),snapshot_sha256:'c'.repeat(64),
      disposition:'further_authorized_review_needed',confirm_review_without_clearance:true});
    reviewed=true;
    return {status:200,data:{review,hold_active:true,clearance_available:false,deduplicated:false}};
  },[concernSource]);
  await turn();
  c.elements.get('sources').children[0].children.find(el=>el.tag==='button').listeners.click();await turn();
  const detail=c.elements.get('source-detail');
  const submit=descendant(detail,el=>el.textContent==='Record independent-account review');
  const select=descendant(detail,el=>el.tag==='select');
  const check=descendant(detail,el=>el.tag==='input'&&el.type==='checkbox');
  assert.equal(submit.disabled,true);
  submit.listeners.click();await turn();
  assert.equal(c.calls.filter(call=>call.options.method==='POST').length,0);
  select.value='further_authorized_review_needed';select.listeners.change();assert.equal(submit.disabled,true);
  check.checked=true;check.listeners.change();assert.equal(submit.disabled,false);
  submit.listeners.click();await turn();
  assert.equal(c.calls.filter(call=>call.options.method==='POST').length,1);
  assert.ok(texts(detail).some(text=>text.includes('reviewer')&&text.includes('hold remains active')));
  assert.match(c.elements.get('status').textContent,/no clearance or referral was issued/);
  assert.equal(descendant(detail,el=>el.textContent==='Record independent-account review'),undefined);
  assert.equal(descendant(detail,el=>el.textContent==='Approve this version for local retrieval'),undefined);
  submit.listeners.click();await turn();
  assert.equal(c.calls.filter(call=>call.options.method==='POST').length,1);
});


test('recognized PubMed alias detail shows canonical hold without changing original link or enabling approval',async()=>{
  const alias={...concernSource,id:33,version:1,status:'pending',url:'https://www.ncbi.nlm.nih.gov/pubmed/123?report=abstract'};
  const held=withHold(alias,concern);
  held.safety_hold.canonical_pubmed_url=concernSource.url;
  const c=controller(false,(path)=>{
    assert.equal(path,'/api/dev/knowledge/sources/33');
    return {status:200,data:held};
  },[alias]);
  await turn();
  c.elements.get('sources').children[0].children.find(el=>el.tag==='button').listeners.click();await turn();
  const detail=c.elements.get('source-detail');
  assert.ok(descendant(detail,el=>el.tag==='a'&&el.href===alias.url));
  assert.ok(descendant(detail,el=>el.tag==='a'&&el.href===concernSource.url));
  assert.ok(texts(detail).some(text=>text.includes('recognized PubMed URLs and versions')));
  assert.equal(descendant(detail,el=>el.textContent==='Approve this version for local retrieval'),undefined);
  assert.equal(descendant(detail,el=>el.textContent==='Record independent-account review'),undefined);
  assert.equal(c.calls.filter(call=>call.options.method==='POST').length,0);
});

test('ClinVar alias pending detail exposes canonical requirement and does not offer approval',async()=>{
  const canonical='https://www.ncbi.nlm.nih.gov/clinvar/variation/123/';
  const alias={...concernSource,id:38,status:'pending',url:'https://ncbi.nlm.nih.gov/clinvar/variation/VCV000000123.2/'};
  const c=controller(false,(path)=>{
    assert.equal(path,'/api/dev/knowledge/sources/38');
    return {status:200,data:{...alias,clinvar_version_requirement:{
      canonical_clinvar_url:canonical,requires_version_provenance:true,
      minimum_metadata_observed_at:'2026-12-31T01:00:00Z',approval_blocked:true}}};
  },[alias]);
  await turn();
  c.elements.get('sources').children[0].children.find(el=>el.tag==='button').listeners.click();await turn();
  const detail=c.elements.get('source-detail');
  assert.ok(descendant(detail,el=>el.tag==='a'&&el.href===alias.url));
  assert.ok(descendant(detail,el=>el.tag==='a'&&el.href===canonical));
  assert.ok(texts(detail).some(text=>text.includes('Ordinary approval is blocked')));
  assert.equal(descendant(detail,el=>el.textContent==='Approve this version for local retrieval'),undefined);
  assert.equal(c.calls.filter(call=>call.options.method==='POST').length,0);
});

test('explicit enriched ClinVar approval discloses withdrawal and posts exact review binding',async()=>{
  const canonical='https://www.ncbi.nlm.nih.gov/clinvar/variation/123/';
  const linked={...concernSource,id:39,status:'pending',url:canonical,discovery_provenance:{
    provider:'clinvar',topic:'hbb',retrieved_at:'2026-12-31T00:00:00Z',snapshot_sha256:'f'.repeat(64),
    query:'fixed synthetic topic',record:{id:'123',metadata_sha256:'b'.repeat(64),vcv_accession_version_reported:'VCV000000123.2'}}};
  let approved=false;
  const c=controller(false,(path,options)=>{
    if(path.endsWith('/observations'))return {status:200,data:{count:0,observations:[]}};
    if(path.endsWith('/approve')){
      assert.deepEqual(JSON.parse(options.body),{version_sha256:linked.version_sha256,provenance_reviewed:true});
      approved=true;
      return {status:200,data:{...linked,status:'approved',identity_alias_withdrawals:2}};
    }
    assert.equal(path,'/api/dev/knowledge/sources/39');
    return {status:200,data:{...linked,status:approved?'approved':'pending'}};
  },[linked]);
  await turn();
  c.elements.get('sources').children[0].children.find(el=>el.tag==='button').listeners.click();await turn();
  const detail=c.elements.get('source-detail');
  assert.ok(texts(detail).some(text=>text.includes('withdraws approved manual aliases')));
  const button=descendant(detail,el=>el.textContent==='Approve this version for local retrieval');
  const checkbox=descendant(detail,el=>el.tag==='input'&&el.type==='checkbox');
  button.listeners.click();await turn();assert.equal(approved,false);
  checkbox.checked=true;checkbox.listeners.change();button.listeners.click();await turn();
  assert.equal(approved,true);
  assert.match(c.elements.get('status').textContent,/2 additional approved versions withdrawn/);
});

test('local inventory is available with public lookup disabled; exact scoped search excludes alias expansion',async()=>{
  const c=controller(false,(path,options)=>{
    assert.equal(path,'/api/dev/knowledge/search');
    assert.deepEqual(JSON.parse(options.body),{query:'violet',use_terms:false,discovery_scope:{provider:'clinvar',topic:'hbb'}});
    return {status:200,data:{results:[],normalization:{status:'disabled'},discovery_scope:{provider:'clinvar',topic:'hbb'},notice:'Original discovery query only.'}};
  });
  await turn();
  const provider=c.elements.get('scope-provider'),topic=c.elements.get('scope-topic');
  assert.equal(provider.disabled,false);
  assert.match(c.elements.get('scope-summary').textContent,/1 of 3 fixed discovery topics/);
  assert.match(c.elements.get('scope-summary').textContent,/Manual excerpts: 2 approved/);
  c.elements.get('use-terms').checked=true;
  provider.value='clinvar';provider.listeners.change();
  assert.equal(topic.value,'hbb');assert.equal(topic.disabled,false);
  assert.equal(c.elements.get('use-terms').checked,false);assert.equal(c.elements.get('use-terms').disabled,true);
  assert.match(c.elements.get('scope-summary').textContent,/1 approved, 1 pending/);
  assert.match(c.elements.get('scope-summary').textContent,/1 approved with EFetch/);
  c.elements.get('query').value='violet';
  c.elements.get('search-form').listeners.submit({preventDefault(){}});await turn();
  assert.ok(texts(c.elements.get('results')).some(t=>t.includes('No approved excerpt matched')));
  assert.equal(c.calls.filter(call=>call.options.method==='POST').length,1);
  assert.equal(c.elements.get('discover').disabled,true);
  provider.value='';provider.listeners.change();
  assert.equal(c.elements.get('use-terms').disabled,false);assert.equal(topic.disabled,true);
  assert.equal(c.elements.get('results').children.length,0);
});

test('scoped result cannot render after scope changes or mismatched response',async()=>{
  let response;
  const c=controller(false,(path,options)=>{
    assert.equal(path,'/api/dev/knowledge/search');
    return new Promise(resolve=>{response=resolve;});
  });
  await turn();
  const provider=c.elements.get('scope-provider');
  c.elements.get('query').value='violet';
  provider.value='clinvar';provider.listeners.change();
  c.elements.get('search-form').listeners.submit({preventDefault(){}});await turn();
  provider.value='clinicaltrials';provider.listeners.change();
  response({status:200,data:{results:[{title:'Stale synthetic hit'}],discovery_scope:{provider:'clinvar',topic:'hbb'}}});
  await turn();assert.equal(c.elements.get('results').children.length,0);
  c.elements.get('search-form').listeners.submit({preventDefault(){}});await turn();
  response({status:200,data:{results:[],discovery_scope:{provider:'clinvar',topic:'hbb'}}});
  await turn();assert.match(c.elements.get('status').textContent,/Unexpected scoped search response/);
  assert.equal(c.elements.get('results').children.length,0);
});

test('inventory refresh failure never silently broadens selected scope',async()=>{
  let failed=false;
  const c=controller(false,()=>{throw Error('Unexpected search request');},[],()=>failed?
    {status:409,data:{detail:'Synthetic integrity issue'}}:{status:200,data:inventory});
  await turn();
  const provider=c.elements.get('scope-provider');
  provider.value='clinvar';provider.listeners.change();failed=true;
  c.elements.get('refresh').listeners.click();await turn();
  assert.equal(provider.value,'clinvar');
  assert.match(c.elements.get('scope-summary').textContent,/inventory unavailable/);
  assert.equal(c.elements.get('scope-topic').value,'hbb');
  assert.match(c.elements.get('coverage').textContent,/no counts reported/);
  assert.doesNotMatch(c.elements.get('scope-topic').textContent,/1 approved/);
  c.elements.get('query').value='violet';
  c.elements.get('search-form').listeners.submit({preventDefault(){}});await turn();
  assert.match(c.elements.get('status').textContent,/no unscoped fallback/);
  assert.equal(c.calls.filter(call=>call.options.method==='POST').length,0);
});


test('trial alias detail exposes canonical quarantine requirement and withholds ordinary approval',async()=>{
  const canonical='https://clinicaltrials.gov/study/NCT00000001';
  const alias={...concernSource,id:41,status:'pending',url:'https://www.clinicaltrials.gov/ct2/show/NCT00000001'};
  const c=controller(false,(path)=>{
    assert.equal(path,'/api/dev/knowledge/sources/41');
    return {status:200,data:{...alias,trial_quarantine_requirement:{
      canonical_trial_url:canonical,requires_current_discovery_provenance:true,
      minimum_metadata_observed_at:'2026-12-31T01:00:00Z',approval_blocked:true}}};
  },[alias]);
  await turn();
  c.elements.get('sources').children[0].children.find(el=>el.tag==='button').listeners.click();await turn();
  const detail=c.elements.get('source-detail');
  assert.ok(descendant(detail,el=>el.tag==='a'&&el.href===alias.url));
  assert.ok(descendant(detail,el=>el.tag==='a'&&el.href===canonical));
  assert.ok(texts(detail).some(text=>text.includes('Ordinary approval is blocked')));
  assert.ok(texts(detail).some(text=>text.includes('not a clinical safety, eligibility or efficacy finding')));
  assert.equal(descendant(detail,el=>el.textContent==='Approve this version for local retrieval'),undefined);
  assert.equal(c.calls.filter(call=>call.options.method==='POST').length,0);
});

test('integrity-blocked terminology shows no coverage or review action for corrupt mapping',async()=>{
  const term={id:42,source_id:3,source_version_sha256:'1'.repeat(64),content_sha256:'2'.repeat(64),
    canonical:'Mapping requires integrity review',aliases:[],specialty:'Unavailable',kind:'other',status:'pending',
    active_for_search:false,integrity_status:'integrity_review_required'};
  const c=controller(false,()=>{throw Error('Unexpected request');},[],()=>({status:200,data:inventory}),
    {list:{terms:[term],integrity_status:'integrity_review_required'},coverage:{facets:[],integrity_status:'integrity_review_required'}});
  await turn();await turn();
  assert.match(c.elements.get('term-coverage').textContent,/integrity review required/);
  const rows=texts(c.elements.get('terms'));
  assert.ok(rows.some(t=>t.includes('cannot be reviewed or expanded')));
  assert.ok(rows.includes('Revoke term mapping'));
  assert.ok(!rows.includes('Review term mapping'));
  assert.ok(!rows.includes('Read bound source'));
});

test('legacy terminology audit is visibly unpinned and re-review requires exact confirmation',async()=>{
  const term={id:43,source_id:3,source_version_sha256:'1'.repeat(64),content_sha256:'2'.repeat(64),
    canonical:'Synthetic calibration',aliases:['fixture'],specialty:'Synthetic',kind:'test',status:'reviewed',
    active_for_search:false,integrity_status:'verified_payload_only',review_lineage_status:'legacy_unpinned'};
  const c=controller(false,(path,options)=>{
    assert.equal(path,'/api/dev/knowledge/terms/43/review');
    assert.deepEqual(JSON.parse(options.body),{content_sha256:term.content_sha256,source_version_sha256:term.source_version_sha256,content_reviewed:true});
    return {status:200,data:{...term,review_lineage_status:'exact_review_audit'}};
  },[],()=>({status:200,data:inventory}),
    {list:{terms:[term],integrity_status:'integrity_review_required',history_integrity_status:'verified'},coverage:{facets:[],integrity_status:'integrity_review_required'}});
  await turn();await turn();
  const rows=c.elements.get('terms');
  assert.ok(texts(rows).some(t=>t.includes('Legacy review lacks exact audit binding')));
  const review=descendant(rows,el=>el.textContent==='Re-review legacy mapping');
  assert.ok(review);
  assert.ok(!texts(rows).includes('Review term mapping'));
  review.listeners.click();await turn();
  assert.equal(c.calls.filter(call=>call.options.method==='POST').length,0);
  descendant(rows,el=>el.tag==='input').checked=true;
  review.listeners.click();await turn();
  assert.equal(c.calls.filter(call=>call.options.method==='POST').length,1);
});

function fillPacketExcerpt(c,n,{bound=false}={}) {
  const set=(id,value)=>{c.elements.get(id).value=value;};
  if(!bound){set('title','Synthetic packet '+n);set('url','https://example.org/packet-'+n);}
  set('org','Synthetic fixture');set('jurisdiction','Unspecified');set('source-type','manually_supplied_excerpt');
  set('tier','D');set('license','Test-owned synthetic permission only.');
  set('content','Synthetic nonclinical evidence fixture '+n);
  c.elements.get('permission').checked=true;
}
test('packet queues manual and discovery-linked excerpts locally, then submits exact pending-only packet once',async()=>{
  let finish;
  const pending=new Promise(done=>{finish=done;});
  const candidate={...result,receipt_ttl_seconds:900,records:[{...result.records[0],discovery_receipt:'a'.repeat(43)}]};
  const c=controller(true,(path,options)=>{
    if(path.endsWith('/discovery/clinicaltrials'))return {status:200,data:candidate};
    assert.equal(path,'/api/dev/knowledge/source-packets');return pending;
  });
  await turn();
  fillPacketExcerpt(c,1);c.elements.get('packet-add').listeners.click();await turn();
  assert.equal(c.calls.filter(x=>x.options.method==='POST').length,0);
  assert.match(c.elements.get('packet-count').textContent,/1 of 12/);
  c.select('clinicaltrials');c.submit();await turn();
  c.elements.get('discovery-results').children[0].children.find(n=>n.textContent==='Bind metadata to authorized excerpt').listeners.click();await turn();
  fillPacketExcerpt(c,2,{bound:true});c.elements.get('packet-add').listeners.click();await turn();
  assert.match(c.elements.get('packet-count').textContent,/2 of 12/);
  assert.ok(!texts(c.elements.get('packet-list')).includes('a'.repeat(43)));
  c.elements.get('packet-save').listeners.click();await turn();
  assert.equal(c.calls.filter(x=>x.path.endsWith('/source-packets')).length,0);
  c.elements.get('packet-confirm').checked=true;c.elements.get('packet-confirm').listeners.change();
  c.elements.get('packet-save').listeners.click();await turn();
  c.elements.get('packet-save').listeners.click();await turn();
  const requests=c.calls.filter(x=>x.path.endsWith('/source-packets'));assert.equal(requests.length,1);
  const payload=JSON.parse(requests[0].options.body);
  assert.equal(payload.confirm_pending_only,true);assert.equal(payload.sources.length,2);
  assert.equal(payload.sources[0].permission_attested,true);assert.equal(payload.sources[0].discovery_receipt,undefined);
  assert.equal(payload.sources[1].discovery_receipt,'a'.repeat(43));
  assert.equal(payload.sources[1].url,candidate.records[0].url);
  assert.equal(c.elements.get('packet-clear').disabled,true);
  finish({status:200,data:{results:payload.sources.map((x,i)=>({id:i+1,item:i+1,title:x.title,version:1,status:'pending',deduplicated:false})),
    packet_id:17,manifest_sha256:"a".repeat(64),intake_audit_status:"exact_intake_audit_recorded",created_pending:2,deduplicated:0,auto_approved:false,indexed:false}});
  await turn();await turn();
  assert.match(c.elements.get('packet-count').textContent,/No queued/);
  assert.match(c.elements.get('status').textContent,/2 new pending versions/);
  assert.ok(texts(c.elements.get('packet-results')).some(t=>t.includes('pending individual review')));
});
test('failed packet keeps queued excerpts, duplicate URL blocks, session loss clears queue',async()=>{
  let code=409;
  const c=controller(false,()=>({status:code,data:{detail:'Synthetic packet conflict'}}));
  await turn();fillPacketExcerpt(c,1);c.elements.get('packet-add').listeners.click();await turn();
  fillPacketExcerpt(c,1);c.elements.get('packet-add').listeners.click();await turn();
  assert.match(c.elements.get('status').textContent,/one version/);
  assert.match(c.elements.get('packet-count').textContent,/1 of 12/);
  c.elements.get('packet-confirm').checked=true;c.elements.get('packet-confirm').listeners.change();
  c.elements.get('packet-save').listeners.click();await turn();
  assert.match(c.elements.get('packet-count').textContent,/1 of 12/);
  assert.match(c.elements.get('status').textContent,/conflict/);
  code=401;c.elements.get('packet-save').listeners.click();await turn();
  assert.equal(c.elements.get('workspace').hidden,true);
  assert.match(c.elements.get('packet-count').textContent,/No queued/);
  assert.equal(c.elements.get('packet-list').children.length,0);
});

const historySummary={packet_id:17,submitted_by_account_id:2,created_at:'2027-01-01T00:00:00Z',item_count:1,manifest_sha256:'a'.repeat(64),
  created_pending:1,deduplicated:0,auto_approved:false,indexed:false,intake_audit_status:'exact_intake_audit_recorded'};
const historyDetail={...historySummary,items:[{item:1,source_id:7,version:1,version_sha256:'b'.repeat(64),snapshot_sha256:null,
  title:'<img src=x> synthetic',status_at_intake:'pending',current_status:'approved',deduplicated:false}]};
test('history explicitly loads recorded membership and separates historical and current state',async()=>{
  const c=controller(false,path=>{
    if(path.endsWith('/source-packets'))return {status:200,data:{packets:[historySummary],next_before:null}};
    assert.equal(path,'/api/dev/knowledge/source-packets/17');return {status:200,data:historyDetail};
  });
  await turn();
  assert.equal(c.calls.filter(x=>x.path.includes('source-packets')).length,0);
  c.elements.get('packet-history-refresh').listeners.click();await turn();
  c.elements.get('packet-history').children[0].children[1].listeners.click();await turn();
  const detail=texts(c.elements.get('packet-history-detail'));
  assert.ok(detail.includes('<img src=x> synthetic'));
  assert.ok(detail.some(t=>t.includes('at intake: pending · current status: approved')));
  assert.ok(detail.includes('Open current source version'));
  assert.ok(detail.includes('Exact local intake audit recorded'));
  assert.equal(c.calls.filter(x=>x.options.method==='POST').length,0);
});
test('history rejects mismatched manifest and clears displayed detail on session loss',async()=>{
  let code=200, digest='c'.repeat(64);
  const c=controller(false,path=>{
    if(path.endsWith('/source-packets'))return {status:code,data:code===200?{packets:[historySummary],next_before:null}:{detail:'Session revoked'}};
    return {status:200,data:{...historyDetail,manifest_sha256:digest}};
  });
  await turn();c.elements.get('packet-history-refresh').listeners.click();await turn();
  const button=c.elements.get('packet-history').children[0].children[1];
  button.listeners.click();await turn();
  assert.equal(c.elements.get('packet-history-detail').children.length,0);
  assert.match(c.elements.get('status').textContent,/mismatched/);
  digest=historySummary.manifest_sha256;
  button.listeners.click();await turn();
  assert.ok(c.elements.get('packet-history-detail').children.length>0);
  code=401;c.elements.get('packet-history-refresh').listeners.click();await turn();
  assert.equal(c.elements.get('workspace').hidden,true);
  assert.equal(c.elements.get('packet-history').children.length,0);
  assert.equal(c.elements.get('packet-history-detail').children.length,0);
});

test('aggregate and scope counts are withheld if a successful response is inconsistent',async()=>{
  const malformed={...inventory,source_versions_by_status:counts(9,3)};
  const c=controller(false,()=>{throw Error('Unexpected request');},[],()=>({status:200,data:malformed}));
  await turn();
  assert.match(c.elements.get('coverage').textContent,/no counts reported/);
  assert.match(c.elements.get('scope-summary').textContent,/inventory unavailable/);
  assert.equal(c.calls.filter(call=>call.path==='/api/dev/knowledge/status').length,0);
});

test('citation resolution clears prior content and rejects mismatched or out-of-order results',async()=>{
  const hit=(id)=>({chunk_id:'chunk-'+id,source_id:id,source_version:1,title:'Synthetic '+id,
    url:'https://example.org/synthetic-'+id,text:'Synthetic excerpt '+id,score:1,reviewed_by:'clinician',
    content_sha256:'content-'+id,version_sha256:'version-'+id,freshness_status:'date_unknown'});
  const hits=[hit(1),hit(2)];
  const resolved=(h)=>({chunk_id:h.chunk_id,source_id:h.source_id,body:h.text,url:h.url,
    version:1,reviewed_by:h.reviewed_by,content_sha256:h.content_sha256,version_sha256:h.version_sha256});
  let firstReply=()=>({status:200,data:resolved(hits[0])}),secondReply=()=>({status:200,data:resolved(hits[1])});
  const c=controller(false,path=>{
    if(path.endsWith('/search'))return {status:200,data:{results:hits,normalization:{status:'disabled'},notice:'Synthetic'}};
    if(path.endsWith('/chunk-1'))return firstReply();
    if(path.endsWith('/chunk-2'))return secondReply();
    throw Error('Unexpected path '+path);
  });
  await turn();c.elements.get('query').value='synthetic';
  c.elements.get('search-form').listeners.submit({preventDefault(){}});await turn();
  const buttons=c.elements.get('results').children.map(section=>section.children.find(el=>el.tag==='button'));
  const citation=c.elements.get('citation');
  buttons[0].listeners.click();await turn();
  assert.ok(texts(citation).includes(hits[0].text));
  secondReply=()=>({status:409,data:{detail:'Integrity review required'}});
  buttons[1].listeners.click();await turn();
  assert.equal(citation.children.length,0);
  secondReply=()=>({status:200,data:{...resolved(hits[1]),version_sha256:'different'}});
  buttons[1].listeners.click();await turn();
  assert.equal(citation.children.length,0);assert.match(c.elements.get('status').textContent,/no citation displayed/);
  let finish;
  firstReply=()=>new Promise(resolve=>{finish=resolve;});
  secondReply=()=>({status:200,data:resolved(hits[1])});
  buttons[0].listeners.click();await turn();buttons[1].listeners.click();await turn();
  finish({status:200,data:resolved(hits[0])});await turn();
  assert.ok(texts(citation).includes(hits[1].text));assert.ok(!texts(citation).includes(hits[0].text));
});

test('legacy receipt gap requires exact explicit review and damaged receipt does not offer reapproval',async()=>{
  for(const receiptStatus of ['explicit_review_required','integrity_review_required']){
    const manual={...concernSource,id:61,status:'approved',discovery_provenance:null,safety_hold:null,
      review_receipt:{status:receiptStatus,approval_sha256:null}};
    let posted=false;
    const c=controller(false,(path,options)=>{
      if(path.endsWith('/approve')){
        assert.deepEqual(JSON.parse(options.body),{version_sha256:manual.version_sha256,provenance_reviewed:true});
        posted=true;
        return {status:200,data:{...manual,review_receipt:{status:'exact_review_recorded',approval_sha256:'a'.repeat(64)}}};
      }
      assert.equal(path,'/api/dev/knowledge/sources/61');
      return {status:200,data:posted?{...manual,review_receipt:{status:'exact_review_recorded',approval_sha256:'a'.repeat(64)}}:manual};
    },[manual]);
    await turn();
    c.elements.get('sources').children[0].children.find(el=>el.tag==='button').listeners.click();await turn();
    const detail=c.elements.get('source-detail');
    const approve=descendant(detail,el=>el.textContent==='Approve this version for local retrieval');
    if(receiptStatus==='integrity_review_required'){
      assert.equal(approve,undefined);
      assert.ok(texts(detail).some(t=>t.includes('Stored review receipt requires integrity review')));
      assert.equal(posted,false);
    }else{
      assert.ok(texts(detail).some(t=>t.includes('Prior approval has no exact review receipt')));
      const confirm=descendant(detail,el=>el.tag==='input'&&el.type==='checkbox');
      confirm.checked=true;confirm.listeners.change();approve.listeners.click();await turn();
      assert.equal(posted,true);
      assert.ok(texts(detail).some(t=>t.includes('Exact local review receipt SHA-256')));
    }
  }
});

test('ClinVar enriched source detail separates initial fixed discovery and exact version query',async()=>{
  const url='https://www.ncbi.nlm.nih.gov/clinvar/variation/123/';
  const linked={id:23,version:1,version_sha256:'d'.repeat(64),status:'pending',
    title:'Synthetic candidate',url,org:'Synthetic',source_type:'fixture',tier:'D',
    content:'Violet fixture',content_sha256:'e'.repeat(64),license_declaration:'Synthetic permission',
    verification_notice:'Metadata only.',discovery_provenance:{provider:'clinvar',topic:'hbb',
      retrieved_at:'2026-02-01T00:00:00Z',snapshot_sha256:'f'.repeat(64),
      query:'ClinVar ESummary + latest VCV EFetch exact variation 123',
      record:{id:'123',vcv_accession_version_reported:'VCV000000123.2',metadata_sha256:'b'.repeat(64)},
      discovery_origin:{snapshot_sha256:'a'.repeat(64),snapshot:{query:'HBB[gene]',
        retrieved_at:'2026-01-01T00:00:00Z'}}}};
  for(const enriched of [true,false]){
    const data=structuredClone(linked);
    if(!enriched)delete data.discovery_provenance.discovery_origin;
    const c=controller(false,(path)=>{
      if(path==='/api/dev/knowledge/sources/23')return {status:200,data};
      if(path==='/api/dev/knowledge/sources/23/observations')return {status:200,data:{count:0,observations:[]}};
      throw Error('Unexpected '+path);
    },[data]);
    await turn();
    const descendant=(node,predicate)=>predicate(node)?node:(node.children||[]).map(child=>descendant(child,predicate)).find(Boolean);
    const button=descendant(c.elements.get('sources'),el=>el.textContent==='Read excerpt and review');
    assert.ok(button);
    button.listeners.click();await turn();
    const rendered=texts(c.elements.get('source-detail'));
    assert.ok(rendered.some(t=>t.includes('ClinVar ESummary + latest VCV EFetch exact variation 123')));
    assert.equal(rendered.some(t=>t.includes('Initial fixed discovery query: HBB[gene]')),enriched);
    assert.equal(rendered.some(t=>t.includes('Initial discovery retrieved 2026-01-01T00:00:00Z')),enriched);
    assert.equal(rendered.some(t=>t.includes('Recorded metadata query:')),!enriched);
    assert.equal(c.calls.filter(call=>call.options.method==='POST').length,0);
  }
});

test('packet history distinguishes legacy unpinned intake and rejects changed audit status',async()=>{
  const legacy={...historySummary,intake_audit_status:'legacy_manifest_unpinned'};
  let status='legacy_manifest_unpinned';
  const c=controller(false,path=>path.endsWith('/source-packets')
    ? {status:200,data:{packets:[legacy],next_before:null}}
    : {status:200,data:{...historyDetail,intake_audit_status:status}});
  await turn();c.elements.get('packet-history-refresh').listeners.click();await turn();
  const button=c.elements.get('packet-history').children[0].children[1];
  button.listeners.click();await turn();
  assert.ok(texts(c.elements.get('packet-history-detail')).some(t=>t.includes('original manifest digest was not separately recorded')));
  status='exact_intake_audit_recorded';
  button.listeners.click();await turn();
  assert.equal(c.elements.get('packet-history-detail').children.length,0);
  assert.match(c.elements.get('status').textContent,/mismatched/);
});

test('individual source intake diagnostics distinguish pinned, legacy and damaged histories',async()=>{
  for(const [audit,history,notice,blocked] of [
    ['exact_intake_audit_recorded','consistent','Exact local source intake audit recorded',false],
    ['legacy_intake_unpinned','consistent','Legacy intake lacks exact original audit binding',false],
    ['integrity_review_required','integrity_review_required','Stored source intake or withdrawal audit requires integrity review',true],
    ['exact_intake_audit_recorded','integrity_review_required','Stored source intake or withdrawal audit requires integrity review',true],
  ]){
    const source={...concernSource,id:62,status:'pending',discovery_provenance:null,safety_hold:null,
      intake_audit_status:audit,intake_history_status:history};
    let revoked=false;
    const c=controller(false,(path,options)=>{
      if(path.endsWith('/revoke')){revoked=true;return {status:200,data:{...source,status:'revoked'}};}
      assert.equal(path,'/api/dev/knowledge/sources/62');
      return {status:200,data:revoked?{...source,status:'revoked'}:source};
    },[source]);
    await turn();
    c.elements.get('sources').children[0].children.find(el=>el.tag==='button').listeners.click();await turn();
    const detail=c.elements.get('source-detail');
    assert.ok(texts(detail).some(t=>t.includes(notice)));
    assert.equal(Boolean(descendant(detail,el=>el.textContent==='Approve this version for local retrieval')),!blocked);
    // Reviewers may reject an ordinary pending source without approving it
    // first; both healthy and damaged pending versions have the safety action.
    const withdraw=descendant(detail,el=>el.textContent==='Withdraw pending version');
    assert.ok(withdraw);
    withdraw.listeners.click();await turn();
    assert.equal(revoked,true);
    assert.equal(c.calls.filter(call=>call.path.endsWith('/approve')).length,0);
    assert.equal(Boolean(descendant(detail,el=>el.textContent==='Approve this version for local retrieval')),false);
  }
});

test('review receipt details distinguish exact original approval audit from legacy membership',async()=>{
  for(const [auditStatus,notice] of [
    ['exact_approval_audit_recorded','Original local approval audit binds this exact receipt'],
    ['legacy_approval_audit_unpinned','Legacy review receipt has a membership-only audit'],
  ]){
    const source={...concernSource,id:63,status:'approved',discovery_provenance:null,safety_hold:null,
      review_receipt:{status:'exact_review_recorded',approval_sha256:'a'.repeat(64),audit_status:auditStatus}};
    const c=controller(false,path=>{
      assert.equal(path,'/api/dev/knowledge/sources/63');return {status:200,data:source};
    },[source]);
    await turn();
    c.elements.get('sources').children[0].children.find(el=>el.tag==='button').listeners.click();await turn();
    assert.ok(texts(c.elements.get('source-detail')).some(t=>t.includes(notice)));
    assert.equal(c.calls.filter(call=>call.options.method==='POST').length,0);
  }
});
