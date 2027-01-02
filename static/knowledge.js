(() => {
  'use strict';
  const $ = id => document.getElementById(id);
  let generation = 0;
  let sourceGeneration = 0, discoveryView = 0, searchView = 0, citationView = 0, inventoryView = 0;
  let scopeProviders = [], manualCounts = null, inventoryAvailable = false;
  let discoveryProviders = [], discoveryEnabled = false, discoveryBusy = false;
  let selectedReceipt = null;
  let packet = [], packetBusy = false;
  let packetHistoryView = 0, packetDetailView = 0, packetHistoryBefore = null;
  let loadedSources = [];
  function clearBinding() {
    selectedReceipt = null;
    $('url').readOnly = false;
    $('intake-provenance').textContent = 'Manual excerpt; no server-observed discovery snapshot attached.';
    $('clear-provenance').hidden = true;
  }
  function attachCandidate(provider,item,ttl) {
    if ($('content').value.trim() || $('license').value.trim() || $('permission').checked)
      throw new Error('Clear the previous supplied excerpt and permission declaration before binding another candidate.');
    selectedReceipt = item.discovery_receipt;
    $('url').value = item.url;
    $('url').readOnly = true;
    $('title').value = item.title.slice(0,300);
    $('intake-provenance').textContent = provider+' '+item.id+(item.vcv_accession_version_reported?' · VCV '+item.vcv_accession_version_reported:'')+' — server-observed metadata snapshot selected; receipt expires within '+ttl+' seconds. Supply a separately authorized excerpt and review the original record.';
    $('clear-provenance').hidden = false;
    status('Discovery metadata selected for pending intake. Nothing has been indexed.');
  }
  function provenanceText(provenance) {
    return `${provenance.provider} · ${provenance.topic} · ${provenance.record.id} · retrieved ${provenance.retrieved_at} · snapshot SHA-256 ${provenance.snapshot_sha256} · metadata only, not source-content or license verification.`;
  }
  function monitorText(monitor) {
    const age = monitor.age_days === null ? 'observation age unknown' : monitor.age_days+' days since metadata observation';
    return 'Last observed '+monitor.last_metadata_observed_at+' · '+age+
      (monitor.recheck_due ? ' · recheck due' : '')+' · '+monitor.last_outcome.replaceAll('_',' ')+
      ' · metadata only; clinical currency not verified.';
  }
  const element = (tag, value, className) => {
    const item = document.createElement(tag);
    if (value !== undefined) item.textContent = String(value);
    if (className) item.className = className;
    return item;
  };
  const status = (message = '', error = false) => {
    $('status').textContent = message;
    $('status').setAttribute('data-error', String(error));
  };
  async function api(path, body) {
    const response = await fetch('/api/dev' + path, {
      credentials: 'same-origin',
      headers: { 'Content-Type': 'application/json' },
      ...(body === undefined ? {} : { method: 'POST', body: JSON.stringify(body) }),
    });
    const data = await response.json();
    if (!response.ok) {
      if (response.status === 401 || response.status === 403) {
        generation++;
        inventoryAvailable=false;scopeProviders=[];manualCounts=null;
        $('scope-provider').replaceChildren();$('scope-provider').disabled=true;
        $('scope-topic').replaceChildren();$('scope-topic').disabled=true;$('scope-summary').textContent='';$('coverage').textContent='';
        $('workspace').hidden = true;
        $('sources').replaceChildren(); $('results').replaceChildren();
        $('citation').replaceChildren(); $('source-detail').replaceChildren(); $('terms').replaceChildren(); $('term-source').replaceChildren(); $('term-coverage').textContent='';$('discovery-results').replaceChildren();$('discovery-specialty').replaceChildren();$('genomics-resources').replaceChildren();$('discovery-provider').replaceChildren();$('discovery-status').textContent='';discoveryEnabled=false;discoveryProviders=[];loadedSources=[];clearBinding();$('source-form').reset();packet=[];packetBusy=false;$('packet-results').replaceChildren();$('packet-confirm').checked=false;clearPacketHistory();renderPacket();updateDiscoveryControls();
      }
      throw new Error(typeof data.detail === 'string' ? data.detail : 'Request failed. Check the fields and source permissions.');
    }
    return data;
  }
  async function action(fn) {
    status();
    try { return await fn(); } catch (error) { status(error.message || 'Request failed.', true); }
  }
  function sourceLink(url) {
    const link = element('a', url);
    // Server validates public HTTPS URLs. Validate protocol again before assigning.
    const parsed = new URL(url);
    if (parsed.protocol !== 'https:') throw new Error('Unsupported source URL.');
    link.href = parsed.href;
    link.target = '_blank'; link.rel = 'noopener noreferrer';
    return link;
  }
  function clearSearch() {
    searchView++;citationView++;$('results').replaceChildren();$('citation').replaceChildren();
  }
  function option(label,value) {const item=element('option',label);item.value=value;return item;}
  function selectedScope() {
    const provider=scopeProviders.find(item=>item.id===$('scope-provider').value);
    if(!$('scope-provider').value)return null;
    const topic=provider?.topics.find(item=>item.id===$('scope-topic').value);
    if(!inventoryAvailable||!topic)throw new Error('Discovery inventory unavailable or scope invalid; no unscoped fallback.');
    return {provider:provider.id,topic:topic.id};
  }
  function updateScopeSummary() {
    const scoped=!!$('scope-provider').value;
    $('use-terms').disabled=scoped;
    if(scoped)$('use-terms').checked=false;
    const provider=scopeProviders.find(item=>item.id===$('scope-provider').value);
    const topic=provider?.topics.find(item=>item.id===$('scope-topic').value);
    if(!inventoryAvailable){$('scope-summary').textContent='Local discovery inventory unavailable; no scoped search submitted.';return;}
    if(scoped&&!topic){$('scope-summary').textContent='Previously selected scope unavailable; select another topic or explicitly choose all approved excerpts.';return;}
    if(!topic){
      const count=scopeProviders.flatMap(item=>item.topics).filter(t=>t.source_versions_by_status.approved>0).length;
      const total=scopeProviders.reduce((sum,item)=>sum+item.topics.length,0);
      $('scope-summary').textContent=count+' of '+total+' fixed discovery topics have approved linked excerpts. Manual excerpts: '+manualCounts.approved+' approved, '+manualCounts.pending+' pending, '+manualCounts.revoked+' revoked, '+manualCounts.superseded+' superseded. Manual excerpts are not attributed to a discovery topic. This is not clinical coverage.';
      return;
    }
    const c=topic.source_versions_by_status;
    $('scope-summary').textContent=topic.label+': '+c.approved+' approved, '+c.pending+' pending, '+c.revoked+' revoked, '+c.superseded+' superseded source versions.'
      +(provider.id==='clinvar'?' '+topic.approved_efetch_version_sources+' approved with EFetch version provenance.':'')
      +' Scope reflects the original discovery query, not validated specialty relevance. Alias expansion is disabled for scoped search.';
  }
  function selectScopeProvider(previous='') {
    const provider=scopeProviders.find(item=>item.id===$('scope-provider').value);
    $('scope-topic').replaceChildren();
    if(!provider){
      $('scope-topic').appendChild(option('Choose a provider to scope search',''));
      if(previous&&$('scope-provider').value){
        $('scope-topic').appendChild(option('Previously selected topic unavailable',previous));
        $('scope-topic').value=previous;
      }
      $('scope-topic').disabled=true;
    }else{
      for(const topic of provider.topics)
        $('scope-topic').appendChild(option(topic.label+' — '+topic.source_versions_by_status.approved+' approved',topic.id));
      if(previous&&!provider.topics.some(topic=>topic.id===previous)){
        $('scope-topic').appendChild(option('Previously selected topic unavailable',previous));
        $('scope-topic').value=previous;
      }else if(previous)$('scope-topic').value=previous;
      $('scope-topic').disabled=!inventoryAvailable;
    }
    updateScopeSummary();
  }
  function invalidateTopicInventory() {
    const oldProvider=$('scope-provider').value,oldTopic=$('scope-topic').value;
    inventoryAvailable=false;scopeProviders=[];manualCounts=null;
    $('coverage').textContent='Verified inventory unavailable; no counts reported.';
    $('scope-provider').replaceChildren(option('All approved excerpts',''));
    if(oldProvider){
      $('scope-provider').appendChild(option('Previously selected provider unavailable',oldProvider));
      $('scope-provider').value=oldProvider;
      clearSearch();
    }
    $('scope-provider').disabled=false;
    selectScopeProvider(oldTopic);
  }
  async function loadTopicInventory(expected,view) {
    try {
      const data=await api('/knowledge/discovery/inventory');
      if(generation!==expected||inventoryView!==view)return;
      const keys=['approved','pending','revoked','superseded'];
      const nonnegative=n=>Number.isSafeInteger(n)&&n>=0;
      const validCounts=c=>!!c&&keys.every(k=>nonnegative(c[k]));
      if(data.integrity_status!=='consistent'||data.clinical_coverage!==false||data.external_connectors!=='not invoked'||
          !Array.isArray(data.providers)||!validCounts(data.manual_source_versions_by_status)||
          !validCounts(data.source_versions_by_status)||!nonnegative(data.approved_chunks)||
          data.approved_chunks<data.source_versions_by_status.approved||
          (!data.source_versions_by_status.approved&&data.approved_chunks!==0)||
          new Set(data.providers.map(p=>p.id)).size!==data.providers.length||
          data.providers.some(p=>!Array.isArray(p.topics)||new Set(p.topics.map(t=>t.id)).size!==p.topics.length||
            p.topics.some(t=>!validCounts(t.source_versions_by_status)||
            !nonnegative(t.approved_efetch_version_sources)||
            t.approved_efetch_version_sources>t.source_versions_by_status.approved)))
        throw new Error('Unexpected discovery inventory.');
      const topics=data.providers.flatMap(p=>p.topics);
      if(keys.some(k=>data.manual_source_versions_by_status[k]+topics.reduce((n,t)=>n+t.source_versions_by_status[k],0)!==data.source_versions_by_status[k]))
        throw new Error('Inconsistent inventory totals.');
      const oldProvider=$('scope-provider').value, oldTopic=$('scope-topic').value;
      scopeProviders=data.providers;manualCounts=data.manual_source_versions_by_status;inventoryAvailable=true;
      $('scope-provider').replaceChildren(option('All approved excerpts',''));
      for(const provider of scopeProviders)$('scope-provider').appendChild(option(provider.label,provider.id));
      if(scopeProviders.some(p=>p.id===oldProvider))$('scope-provider').value=oldProvider;
      else if(oldProvider){
        // A previously selected scope is not silently broadened.
        $('scope-provider').appendChild(option('Previously selected provider unavailable',oldProvider));
        $('scope-provider').value=oldProvider;
      }
      $('scope-provider').disabled=false;selectScopeProvider(oldTopic);
      $('coverage').textContent=`${data.approved_chunks} approved chunks. Source versions: ${JSON.stringify(data.source_versions_by_status)}. Locally checked inventory; no clinical coverage claim.`;
    }catch(error){
      if(generation!==expected||inventoryView!==view)return;
      invalidateTopicInventory();
    }
  }
  async function loadSources() {
    const expected = generation, view=++inventoryView;
    invalidateTopicInventory();
    let items;
    try {items=await api('/knowledge/sources');}
    catch(error){
      if(generation===expected&&inventoryView===view)await loadTopicInventory(expected,view);
      throw error;
    }
    if (generation !== expected||inventoryView!==view) return;
    loadedSources=items;
    $('sources').replaceChildren();
    $('term-source').replaceChildren(element('option', 'Select an approved source'));
    $('term-source').firstChild.value = '';
    for (const source of items.filter(item => item.status === 'approved')) {
      const option = element('option', `${source.title} — version ${source.version}`);
      option.value = String(source.id); option.dataset.version = source.version_sha256;
      $('term-source').appendChild(option);
    }
    if (!items.length) $('sources').appendChild(element('p', 'No supplied sources. Nothing is indexed until intake and review.'));
    for (const source of items) {
      const row = element('article');
      row.appendChild(element('h3', source.title));
      row.appendChild(element('p', `Version ${source.version} · ${source.status} · ${source.source_date || 'publication date unknown'}`, 'meta'));
      if (source.metadata_monitor) row.appendChild(element('p',monitorText(source.metadata_monitor),'meta'));
      const review = element('button', 'Read excerpt and review');
      review.type = 'button';
      review.addEventListener('click', () => action(() => showSource(source.id)));
      row.appendChild(review);
      $('sources').appendChild(row);
    }
    await loadTopicInventory(expected,view);
    if(generation===expected&&inventoryView===view)await loadTerms();
  }
  const concernDispositions = {
    hold_supported:'Maintain hold based on reviewed metadata',
    insufficient_information_keep_hold:'Insufficient information — maintain hold',
    further_authorized_review_needed:'Further authorized review needed — maintain hold',
  };
  function renderConcernHold(holder,source,expected,session) {
    const hold=source.safety_hold;
    if(!hold?.hold_active)return;
    const block=element('section');
    block.append(element('h4','PubMed safety hold'),
      element('p','Ordinary approval is blocked for this PMID across recognized PubMed URLs and versions. Review records cannot clear the hold or restore retrieval. No external notification is sent.','warning'));
    if(hold.canonical_pubmed_url&&hold.canonical_pubmed_url!==source.url)block.appendChild(sourceLink(hold.canonical_pubmed_url));
    for(const concern of hold.concerns){
      const section=element('section');
      section.append(element('h4','Recorded concern — source version '+concern.source_version),
        element('p','Observation '+concern.observation_id+' · '+concern.observed_at+' · recorded by '+concern.recorded_by_username),
        element('p','Version SHA-256: '+concern.version_sha256+' · observation SHA-256: '+concern.snapshot_sha256,'meta'),
        element('pre',JSON.stringify(concern.record,null,2)));
      for(const review of concern.reviews){
        section.appendChild(element('p',concernDispositions[review.disposition]+' · '+review.reviewed_by_username+' · '+review.reviewed_at+' · hold remains active.'));
      }
      if(!concern.reviews.length)section.appendChild(element('p','No separate-account review recorded.'));
      if(concern.source_id!==source.id){
        const open=element('button','Open the exact quarantined version');open.type='button';
        open.addEventListener('click',()=>action(async()=>{if(sourceGeneration===expected&&generation===session)await showSource(concern.source_id);}));
        section.appendChild(open);
      }else if(concern.can_review===true && hold.clearance_available===false){
        const select=element('select');
        const placeholder=element('option','Select a follow-up disposition');placeholder.value='';
        select.appendChild(placeholder);
        for(const [value,label] of Object.entries(concernDispositions)){
          const option=element('option',label);option.value=value;select.appendChild(option);
        }
        const dispositionLabel=element('label','Follow-up disposition');dispositionLabel.appendChild(select);
        const confirmLabel=element('label',undefined,'checkbox'),confirm=element('input');confirm.type='checkbox';
        confirmLabel.append(confirm,element('span',' I reviewed this exact version and observation. I understand that my record cannot clear the hold, verify clinical validity or send a referral.'));
        const submit=element('button','Record independent-account review');submit.type='button';submit.disabled=true;
        let busy=false,saved=false;
        const valid=()=>Object.hasOwn(concernDispositions,select.value)&&confirm.checked===true;
        const update=()=>{submit.disabled=busy||saved||!valid();};
        select.addEventListener('change',update);confirm.addEventListener('change',update);
        submit.addEventListener('click',()=>action(async()=>{
          if(sourceGeneration!==expected||generation!==session||busy||saved||!valid())return;
          busy=true;update();
          try{
            const result=await api(`/knowledge/sources/${source.id}/concerns/${concern.observation_id}/reviews`,{
              version_sha256:concern.version_sha256,snapshot_sha256:concern.snapshot_sha256,
              disposition:select.value,confirm_review_without_clearance:true
            });
            if(sourceGeneration!==expected||generation!==session)return;
            if(result.hold_active!==true||result.clearance_available!==false)throw new Error('Unexpected concern review response; reload source detail.');
            saved=true;
            await showSource(source.id);
            if(generation===session)status('Review recorded locally. The safety hold remains active; no clearance or referral was issued.');
          } finally{busy=false;update();}
        }));
        section.append(dispositionLabel,confirmLabel,submit);
      }else{
        section.appendChild(element('p',concern.reviewed_by_current_account?'Your immutable review is already recorded.':'A separate eligible clinician account is required; the hold remains active.'));
      }
      block.appendChild(section);
    }
    holder.appendChild(block);
  }
  async function showSource(id) {
    const expected = ++sourceGeneration;
    const session = generation;
    const source = await api(`/knowledge/sources/${id}`);
    if (sourceGeneration !== expected || generation !== session) return;
    const holder = $('source-detail'); holder.replaceChildren();
    holder.appendChild(element('h3', `${source.title} — version ${source.version}`));
    holder.appendChild(sourceLink(source.url));
    holder.appendChild(element('p', `${source.status} · ${source.org} · ${source.source_type} · supplied tier ${source.tier}`));
    holder.appendChild(element('p', `Stored excerpt SHA-256: ${source.content_sha256}`, 'meta'));
    holder.appendChild(element('p', `Version SHA-256: ${source.version_sha256}`, 'meta'));
    holder.appendChild(element('p', `Permission declaration: ${source.license_declaration}`));
    holder.appendChild(element('p', source.verification_notice, 'warning'));
    const intakeBlocked=source.intake_audit_status==='integrity_review_required'||source.intake_history_status==='integrity_review_required';
    if(intakeBlocked)
      holder.appendChild(element('p','Stored source intake or withdrawal audit requires integrity review. Approval is blocked; withdrawal remains available.','warning'));
    else if(source.intake_audit_status==='exact_intake_audit_recorded')
      holder.appendChild(element('p','Exact local source intake audit recorded; supplied excerpt not independently verified.','meta'));
    else if(source.intake_audit_status==='legacy_intake_unpinned')
      holder.appendChild(element('p','Legacy intake lacks exact original audit binding. Explicit version and permission review is required for pending approval.','warning'));
    if(source.review_receipt?.status==='exact_review_recorded'){
      holder.appendChild(element('p','Exact local review receipt SHA-256: '+source.review_receipt.approval_sha256,'meta'));
      if(source.review_receipt.audit_status==='exact_approval_audit_recorded')
        holder.appendChild(element('p','Original local approval audit binds this exact receipt.','meta'));
      else if(source.review_receipt.audit_status==='legacy_approval_audit_unpinned')
        holder.appendChild(element('p','Legacy review receipt has a membership-only audit; its original approval digest was not independently pinned.','warning'));
    }
    else if(source.review_receipt?.status==='explicit_review_required')
      holder.appendChild(element('p','Prior approval has no exact review receipt. Review this version and its permission again, or withdraw it. Retrieval remains blocked until review.','warning'));
    else if(source.review_receipt?.status==='integrity_review_required')
      holder.appendChild(element('p','Stored review receipt requires integrity review. Do not reuse or reapprove altered evidence. Withdrawal remains available.','warning'));
    if (source.discovery_provenance) {
      holder.appendChild(element('p', provenanceText(source.discovery_provenance), 'meta'));
      holder.appendChild(element('pre', JSON.stringify(source.discovery_provenance.record, null, 2)));
      const origin=source.discovery_provenance.discovery_origin;
      if(origin){
        holder.appendChild(element('p','Initial fixed discovery query: '+origin.snapshot.query));
        holder.appendChild(element('p','Initial discovery retrieved '+origin.snapshot.retrieved_at+' · snapshot SHA-256 '+origin.snapshot_sha256,'meta'));
        holder.appendChild(element('p','Version-confirmation query: '+source.discovery_provenance.query));
      }else{
        holder.appendChild(element('p','Recorded metadata query: '+source.discovery_provenance.query));
      }
      if (source.metadata_monitor) holder.appendChild(element('p',monitorText(source.metadata_monitor),'meta'));
      const history=await api(`/knowledge/sources/${id}/observations`);
      if (sourceGeneration !== expected || generation !== session) return;
      const trail=element('section');trail.appendChild(element('h4','Metadata observation history'));
      trail.appendChild(element('p',history.count+' recorded comparisons; showing up to 20. No clinical currency or retraction finding.'));
      for(const observation of history.observations){
        const details=element('details');
        details.appendChild(element('summary',observation.observed_at+' · '+observation.outcome.replaceAll('_',' ')));
        details.appendChild(element('p','Recorded by '+observation.recorded_by_username+' · snapshot SHA-256 '+observation.snapshot_sha256,'meta'));
        details.appendChild(element('pre',JSON.stringify(observation.snapshot.record,null,2)));
        trail.appendChild(details);
      }
      if(source.discovery_provenance.provider==='pubmed'&&history.observations.some(observation=>
        observation.outcome==='metadata_changed_quarantined'&&(observation.snapshot.record.linked_publication_notices_reported?.length||observation.snapshot.record.publication_type_concerns_reported?.length)))
        trail.appendChild(element('p','Recorded PubMed safety concern: ordinary replacement approval is blocked pending independent resolution. No clearance workflow is available.','warning'));
      holder.appendChild(trail);
      if(source.status==='approved' && ['pubmed','clinvar','clinicaltrials'].includes(source.discovery_provenance.provider)){
        exactSourceControl(holder,source,expected,session);
        if(source.discovery_provenance.provider==='pubmed')exactSourceControl(holder,source,expected,session,true);
      }
    }
    renderConcernHold(holder,source,expected,session);
    const requirement=source.clinvar_version_requirement;
    if(requirement?.requires_version_provenance){
      holder.appendChild(element('p','Reviewed or confirmed ClinVar metadata requires EFetch version provenance at or after '+requirement.minimum_metadata_observed_at+'. This applies to recognized variation URLs, not clinical validity.','warning'));
      if(requirement.canonical_clinvar_url!==source.url)holder.appendChild(sourceLink(requirement.canonical_clinvar_url));
      if(requirement.approval_blocked)holder.appendChild(element('p','Ordinary approval is blocked for this source version. Submit a new authorized excerpt with current version-confirmed discovery at the canonical URL.','warning'));
    }
    const trialRequirement=source.trial_quarantine_requirement;
    if(trialRequirement?.requires_current_discovery_provenance){
      holder.appendChild(element('p','Recorded trial metadata change requires discovery provenance at or after '+trialRequirement.minimum_metadata_observed_at+' for this exact NCT record. This is not a clinical safety, eligibility or efficacy finding.','warning'));
      if(trialRequirement.canonical_trial_url!==source.url)holder.appendChild(sourceLink(trialRequirement.canonical_trial_url));
      if(trialRequirement.approval_blocked)holder.appendChild(element('p','Ordinary approval is blocked for this source version. Submit and review a new authorized excerpt with current discovery at the canonical NCT URL.','warning'));
    }
    holder.appendChild(element('pre', source.content));
    if (source.status === 'revoked' || source.status === 'superseded') return;
    if (!intakeBlocked && !source.safety_hold?.hold_active && !requirement?.approval_blocked && !trialRequirement?.approval_blocked && source.review_receipt?.status!=='integrity_review_required') {
      const label = element('label', undefined, 'checkbox');
      const checked = document.createElement('input'); checked.type = 'checkbox';
      label.appendChild(checked);
      label.appendChild(element('span', 'I reviewed this supplied excerpt, its permission declaration and any attached discovery snapshot against the original source. Approval is a clinician attestation, not independent verification.'));
      if(source.discovery_provenance?.provider==='clinvar'&&source.discovery_provenance.record.vcv_accession_version_reported)
        label.appendChild(element('span',' This review also withdraws approved manual aliases of the same recognized ClinVar variation.'));
      holder.appendChild(label);
      const approve = element('button', 'Approve this version for local retrieval'); approve.type = 'button';
      approve.disabled = true;
      checked.addEventListener('change', () => { approve.disabled = !checked.checked; });
      approve.addEventListener('click', () => action(async () => {
        if (sourceGeneration !== expected || generation !== session || !checked.checked) return;
        const result=await api(`/knowledge/sources/${id}/approve`, {version_sha256:source.version_sha256, provenance_reviewed:true});
        if (generation !== session || sourceGeneration !== expected) return;
        clearSearch();
        await loadSources(); await showSource(id);
        status('Version explicitly reviewed for local retrieval. No legal or clinical certification is implied.'+(result.identity_alias_withdrawals?' '+result.identity_alias_withdrawals+' additional approved versions withdrawn.':''));
      }));
      holder.appendChild(approve);
    }
    if (source.status === 'approved' || (intakeBlocked && source.status === 'pending')) {
      const revoke = element('button', source.status==='pending'?'Withdraw pending version':'Revoke this version from retrieval'); revoke.type = 'button';
      revoke.addEventListener('click', () => action(async () => {
        if (sourceGeneration !== expected || generation !== session) return;
        await api(`/knowledge/sources/${id}/revoke`, {});
        if (generation !== session || sourceGeneration !== expected) return;
        clearSearch();
        await loadSources(); await showSource(id);
        status('Source revoked from search and citation resolution. Its stored history is preserved.');
      }));
      holder.appendChild(revoke);
    }
  }
  async function search() {
    clearSearch();
    const expected = generation, view=searchView;
    const scope=selectedScope();
    const data = await api('/knowledge/search', { query: $('query').value.trim(), use_terms: scope?false:!!$('use-terms').checked,
      ...(scope?{discovery_scope:scope}:{}) });
    if (generation !== expected||view!==searchView) return;
    $('results').replaceChildren(); $('citation').replaceChildren();
    if(scope&&(data.discovery_scope?.provider!==scope.provider||data.discovery_scope?.topic!==scope.topic||
        data.results.some(hit=>hit.discovery_provenance?.provider!==scope.provider||hit.discovery_provenance?.topic!==scope.topic)))
      throw new Error('Unexpected scoped search response; no results displayed.');
    if (!data.results.length) $('results').appendChild(element('p', 'No approved excerpt matched. No answer or citation is invented.'));
    for (const hit of data.results) {
      const section = element('section');
      section.appendChild(element('h3', hit.title));
      section.appendChild(sourceLink(hit.url));
      section.appendChild(element('p', `Version ${hit.source_version} · ${hit.reviewed_by} · lexical query coverage ${Math.round(hit.score * 100)}% · ${hit.freshness_status}`, 'meta'));
      if (hit.discovery_provenance) section.appendChild(element('p', provenanceText(hit.discovery_provenance),'meta'));
      if (hit.metadata_monitor) section.appendChild(element('p',monitorText(hit.metadata_monitor),'meta'));
      section.appendChild(element('pre', hit.text));
      const resolve = element('button', 'Resolve stored citation and checksum'); resolve.type = 'button';
      resolve.addEventListener('click', () => action(async () => {
        if(generation!==expected||view!==searchView)return;
        const resolving=++citationView;
        $('citation').replaceChildren();
        let citation;
        try {citation=await api(`/knowledge/citations/${hit.chunk_id}`);}
        catch(error){
          if(generation!==expected||view!==searchView||resolving!==citationView)return;
          throw error;
        }
        if (generation !== expected||view!==searchView||resolving!==citationView) return;
        if(citation.chunk_id!==hit.chunk_id||citation.source_id!==hit.source_id||
            citation.version_sha256!==hit.version_sha256||citation.content_sha256!==hit.content_sha256||
            citation.body!==hit.text)
          throw new Error('Stored citation no longer matches this retrieved excerpt; no citation displayed.');
        $('citation').replaceChildren(element('h3', 'Resolved stored excerpt'), sourceLink(citation.url),
          element('p', `Version ${citation.version}; reviewed by ${citation.reviewed_by}; SHA-256 ${citation.content_sha256}`, 'meta'),
          element('pre', citation.body));
        if (citation.discovery_provenance) $('citation').appendChild(element('p',provenanceText(citation.discovery_provenance),'meta'));
        if (citation.metadata_monitor) $('citation').appendChild(element('p',monitorText(citation.metadata_monitor),'meta'));
      }));
      section.appendChild(resolve); $('results').appendChild(section);
    }
    status(`${data.notice} Alias normalization: ${data.normalization.status}.`);
  }
  function intakePayload() {
    return {
      title: $('title').value.trim(), url: $('url').value.trim(), org: $('org').value.trim(),
      jurisdiction: $('jurisdiction').value.trim(), source_type: $('source-type').value.trim(),
      tier: $('tier').value, evidence_strength: $('strength').value || null,
      source_date: $('source-date').value || null, license_declaration: $('license').value.trim(),
      content: $('content').value, permission_attested: $('permission').checked === true,
      ...(selectedReceipt ? {discovery_receipt:selectedReceipt} : {}),
    };
  }
  function resetIntake() {$('source-form').reset();clearBinding();}
  function renderPacket() {
    $('packet-count').textContent=packet.length ? packet.length+' of 12 excerpts queued locally; not stored or indexed.' : 'No queued excerpts.';
    $('packet-confirm').disabled=packetBusy||!packet.length;
    $('packet-save').disabled=packetBusy||!packet.length||!$('packet-confirm').checked;
    $('packet-clear').disabled=packetBusy||!packet.length;
    $('packet-add').disabled=packetBusy||packet.length>=12;
    $('packet-list').replaceChildren();
    for(const [index,item] of packet.entries()) {
      const row=element('article'), detail=element('details');
      row.append(element('h4',item.title),element('p',item.url),
        element('p',item.discovery_receipt?'Discovery-linked; receipt may expire.':'Manual excerpt; no discovery metadata.'));
      detail.append(element('summary','Inspect exact queued excerpt and permission'),
        element('p',item.org+' · '+item.source_type+' · tier '+item.tier+' · '+(item.source_date||'Date unknown')),
        element('p',item.license_declaration),element('pre',item.content));
      row.append(detail);
      const remove=element('button','Remove queued excerpt');remove.type='button';remove.disabled=packetBusy;
      remove.addEventListener('click',()=>{if(packetBusy)return;packet.splice(index,1);$('packet-confirm').checked=false;renderPacket();});
      row.append(remove);$('packet-list').append(row);
    }
  }
  function enqueueExcerpt() {
    if(packetBusy)return;
    if(!$('source-form').reportValidity())return;
    const item=intakePayload();
    if(!item.permission_attested||item.content.trim().length<10||item.license_declaration.length<8)
      throw new Error('Supply the excerpt and its own permission attestation before queuing.');
    if(new URL(item.url).protocol!=='https:')throw new Error('Use a public HTTPS source URL.');
    if(packet.length>=12)throw new Error('A packet can contain at most 12 excerpts.');
    if(packet.some(previous=>new URL(previous.url).href===new URL(item.url).href))
      throw new Error('Queue only one version of a source URL per packet.');
    const next=[...packet,item];
    if(new TextEncoder().encode(JSON.stringify(next)).length>600000)throw new Error('Packet exceeds the combined 600,000-byte limit.');
    packet=next;$('packet-confirm').checked=false;$('packet-results').replaceChildren();
    resetIntake();renderPacket();status('Excerpt queued locally. Nothing has been stored or indexed.');
  }
  async function savePacket() {
    if(packetBusy||!packet.length||!$('packet-confirm').checked)return;
    const expected=generation, count=packet.length;
    packetBusy=true;renderPacket();
    try {
      const response=await api('/knowledge/source-packets',{sources:packet,confirm_pending_only:true});
      if(generation!==expected)return;
      if(!validPacketId(response.packet_id)||!validPacketHash(response.manifest_sha256)||
          response.intake_audit_status!=='exact_intake_audit_recorded'||response.auto_approved!==false||response.indexed!==false||!Array.isArray(response.results)||
          response.results.length!==count||!Number.isInteger(response.created_pending)||!Number.isInteger(response.deduplicated)||
          response.created_pending+response.deduplicated!==count||
          response.results.some((item,i)=>item.item!==i+1||!Number.isInteger(item.id)||item.id<1||
            typeof item.deduplicated!=='boolean'||!['pending','approved','revoked','superseded'].includes(item.status)||
            (!item.deduplicated&&item.status!=='pending'))||
          response.results.filter(item=>item.deduplicated).length!==response.deduplicated)
        throw new Error('Unexpected packet response. Refresh source versions before retrying; queue retained.');
      packet=[];$('packet-confirm').checked=false;renderPacket();$('packet-results').replaceChildren();
      clearPacketHistory();
      $('packet-results').append(element('p','Recorded intake packet #'+response.packet_id));
      for(const item of response.results){
        const row=element('article');row.append(element('h4',item.title),
          element('p','Version '+item.version+' · '+item.status+(item.deduplicated?' · identical existing version':' · pending individual review')));
        const review=element('button','Open source version');review.type='button';
        review.addEventListener('click',()=>action(()=>showSource(item.id)));row.append(review);$('packet-results').append(row);
      }
      await loadSources();
      if(generation!==expected)return;
      status(response.created_pending+' new pending versions saved; '+response.deduplicated+' identical existing versions unchanged. No automatic approval or indexing.');
    } finally {
      if(generation===expected){packetBusy=false;renderPacket();}
    }
  }
  const validPacketId = value => Number.isSafeInteger(value)&&value>0;
  const validPacketHash = value => typeof value==='string'&&/^[0-9a-f]{64}$/.test(value);
  const packetAuditLabels = {
    exact_intake_audit_recorded:'Exact local intake audit recorded',
    legacy_manifest_unpinned:'Legacy intake: original manifest digest was not separately recorded'
  };
  const validPacketSummary = item => item && typeof item.intake_audit_status==='string'&&Object.hasOwn(packetAuditLabels,item.intake_audit_status)&&validPacketId(item.packet_id)&&validPacketHash(item.manifest_sha256)&&
    validPacketId(item.submitted_by_account_id)&&typeof item.created_at==='string'&&Number.isInteger(item.item_count)&&item.item_count>=1&&item.item_count<=12&&
    Number.isInteger(item.created_pending)&&item.created_pending>=0&&Number.isInteger(item.deduplicated)&&item.deduplicated>=0&&
    item.created_pending+item.deduplicated===item.item_count&&item.auto_approved===false&&item.indexed===false;
  function clearPacketHistory() {
    packetHistoryView++;packetDetailView++;packetHistoryBefore=null;
    $('packet-history').replaceChildren();$('packet-history-detail').replaceChildren();
    $('packet-history-older').disabled=true;
  }
  async function loadPacketHistory(before=null) {
    const expected=generation, view=++packetHistoryView;
    packetDetailView++;$('packet-history-detail').replaceChildren();$('packet-history').replaceChildren();
    packetHistoryBefore=null;$('packet-history-older').disabled=true;
    const data=await api('/knowledge/source-packets'+(before===null?'':'?before='+before));
    if(generation!==expected||view!==packetHistoryView)return;
    if(!Array.isArray(data.packets)||data.packets.length>20||!data.packets.every(validPacketSummary)||
       data.packets.some((item,i)=> (i>0&&item.packet_id>=data.packets[i-1].packet_id)||(before!==null&&item.packet_id>=before))||
       (data.next_before!==null&&(!validPacketId(data.next_before)||data.next_before!==data.packets.at(-1)?.packet_id)))
      throw new Error('Unexpected intake history. No packet details displayed.');
    if(!data.packets.length)$('packet-history').append(element('p','No recorded intake packets on this page.'));
    for(const item of data.packets){
      const row=element('article');
      row.append(element('p','Packet #'+item.packet_id+' · '+item.created_at+' · '+item.item_count+' source versions · '+packetAuditLabels[item.intake_audit_status]));
      const open=element('button','Inspect packet #'+item.packet_id);open.type='button';
      open.addEventListener('click',()=>action(()=>showPacketHistory(item)));
      row.append(open);$('packet-history').append(row);
    }
    packetHistoryBefore=data.next_before;$('packet-history-older').disabled=packetHistoryBefore===null;
  }
  async function showPacketHistory(summary) {
    const expected=generation, view=++packetDetailView;
    $('packet-history-detail').replaceChildren();
    const data=await api('/knowledge/source-packets/'+summary.packet_id);
    if(generation!==expected||view!==packetDetailView)return;
    const statuses=['pending','approved','revoked','superseded'];
    if(!validPacketSummary(data)||data.packet_id!==summary.packet_id||data.manifest_sha256!==summary.manifest_sha256||
       data.intake_audit_status!==summary.intake_audit_status||data.item_count!==summary.item_count||data.submitted_by_account_id!==summary.submitted_by_account_id||data.created_at!==summary.created_at||
       data.created_pending!==summary.created_pending||data.deduplicated!==summary.deduplicated||!Array.isArray(data.items)||data.items.length!==data.item_count||
       data.items.some((item,i)=>item.item!==i+1||!validPacketId(item.source_id)||!validPacketId(item.version)||
         !validPacketHash(item.version_sha256)||(item.snapshot_sha256!==null&&!validPacketHash(item.snapshot_sha256))||
         typeof item.title!=='string'||!statuses.includes(item.status_at_intake)||!statuses.includes(item.current_status)||
         typeof item.deduplicated!=='boolean'||(!item.deduplicated&&item.status_at_intake!=='pending'))||
       new Set(data.items.map(item=>item.source_id)).size!==data.item_count||
       data.items.filter(item=>item.deduplicated).length!==data.deduplicated)
      throw new Error('Unexpected or mismatched intake packet. No packet details displayed.');
    const detail=$('packet-history-detail');
    detail.append(element('h4','Packet #'+data.packet_id),element('p','Submitted by account #'+data.submitted_by_account_id+' · '+data.created_at),
      element('p','Manifest SHA-256 '+data.manifest_sha256),element('p',packetAuditLabels[data.intake_audit_status]),
      element('p','Historical intake only; current source status does not establish retrieval eligibility.'));
    for(const item of data.items){
      const row=element('article');row.append(element('h4',item.title),
        element('p','Version '+item.version+' · at intake: '+item.status_at_intake+' · current status: '+item.current_status),
        element('p',item.deduplicated?'Identical existing version at intake':'New version at intake'),
        element('p',item.snapshot_sha256?'Discovery-linked snapshot SHA-256 '+item.snapshot_sha256:'Manual excerpt'));
      const open=element('button','Open current source version');open.type='button';
      open.addEventListener('click',()=>action(()=>showSource(item.source_id)));
      row.append(open);detail.append(row);
    }
  }
  async function intake() {
    const expected = generation;
    const source = await api('/knowledge/sources', intakePayload());
    if (generation !== expected) return;
    resetIntake();
    await loadSources(); await showSource(source.id);
    status(source.deduplicated ? 'Identical immutable version already exists; no duplicate was created.' : 'Pending version saved. Read the excerpt and explicitly review it before retrieval.');
  }
  async function loadTerms() {
    const expected = generation;
    const [data, counts] = await Promise.all([api('/knowledge/terms'), api('/knowledge/terms/coverage')]);
    if (generation !== expected) return;
    const integrityBlocked=data.integrity_status==='integrity_review_required'||counts.integrity_status==='integrity_review_required';
    const historyBlocked=data.history_integrity_status && data.history_integrity_status!=='verified';
    const budgetBlocked=data.integrity_status==='coverage_budget_exceeded'||counts.integrity_status==='coverage_budget_exceeded';
    $('term-coverage').textContent = integrityBlocked ? 'Terminology integrity review required. Alias expansion and coverage are blocked; ordinary excerpt search remains available.' : budgetBlocked ? 'Terminology verification budget exceeded. Alias expansion and coverage are unavailable.' : counts.facets.length ? counts.facets.map(item => `${item.specialty}: ${item.active_terms} active terms, ${item.source_versions} source versions; clinical validation absent`).join('; ') : 'No active reviewed terminology coverage.';
    $('terms').replaceChildren();
    for (const term of data.terms) {
      const article = element('article'); article.dataset.termId = String(term.id);
      const legacy=term.review_lineage_status==='legacy_unpinned';
      const corrupt=term.integrity_status==='integrity_review_required'||term.bound_source_review_required===true;
      article.appendChild(element('h3', term.canonical));
      if(corrupt)article.appendChild(element('p','Stored mapping or its bound source failed integrity checks. It cannot be reviewed or expanded; explicit withdrawal is available.'));
      else article.appendChild(element('p', `${term.aliases.join(', ')} → ${term.canonical} · ${term.specialty} · ${term.kind} · ${term.status} · ${term.active_for_search ? 'active for opt-in search' : 'inactive for search'}`));
      if(legacy&&!corrupt)article.appendChild(element('p','Legacy review lacks exact audit binding. Re-read the mapping and current source, then explicitly review again before alias use.'));
      else if(term.review_lineage_status==='exact_review_audit'&&!corrupt)article.appendChild(element('p','Exact local review audit recorded; not independent clinical validation.'));
      article.appendChild(element('p', `Source ${term.source_id}; version SHA-256 ${term.source_version_sha256}; mapping SHA-256 ${term.content_sha256}`, 'meta'));
      const source = element('button', 'Read bound source'); source.type = 'button';
      source.addEventListener('click', () => action(() => showSource(term.source_id))); if(!corrupt)article.appendChild(source);
      if (term.status !== 'revoked') {
        const label = element('label'); label.className = 'checkbox';
        const check = element('input'); check.type = 'checkbox';
        label.append(check, document.createTextNode(corrupt?' I confirm withdrawal of this exact stored mapping; its historical payload is retained.':' I reviewed this exact mapping and bound source version. This is not independent clinical validation.'));
        article.appendChild(label);
        for (const target of (term.status === 'pending'||legacy) && !corrupt && !historyBlocked && !budgetBlocked ? ['review', 'revoke'] : ['revoke']) {
          const button = element('button', target === 'review' ? (legacy ? 'Re-review legacy mapping' : 'Review term mapping') : 'Revoke term mapping'); button.type = 'button';
          button.addEventListener('click', () => action(async () => {
            if (!check.checked) throw new Error('Read the bound source and attest review of this exact mapping first.');
            button.disabled = true;
            try {
              await api(`/knowledge/terms/${term.id}/${target}`, {content_sha256:term.content_sha256, source_version_sha256:term.source_version_sha256, content_reviewed:true});
              if (generation !== expected) return;
              if(target==='revoke')clearSearch();
              await loadTerms(); status(target === 'review' ? 'Mapping reviewed for opt-in alias search.' : 'Mapping revoked; retained history is not deleted.');
            } finally { button.disabled = false; }
          })); article.appendChild(button);
        }
      }
      $('terms').appendChild(article);
    }
  }
  async function saveTerm() {
    const expected = generation;
    const option = $('term-source').selectedOptions[0];
    if (!option || !option.value) throw new Error('Select a current approved source version.');
    const data = await api('/knowledge/terms', {source_id:Number(option.value),source_version_sha256:option.dataset.version,canonical:$('term-canonical').value.trim(),aliases:$('term-aliases').value.split('\n').map(value => value.trim()).filter(Boolean),specialty:$('term-specialty').value.trim(),kind:$('term-kind').value});
    if (generation !== expected) return;
    $('term-form').reset(); await loadTerms();
    status(data.deduplicated ? 'Immutable mapping already exists; no duplicate created.' : 'Pending mapping saved. Explicit review is required before alias search.');
  }
  function updateDiscoveryControls() {
    const disabled = !discoveryEnabled || discoveryBusy;
    $('discovery-provider').disabled = disabled;
    $('discovery-specialty').disabled = disabled;
    $('discover').disabled = disabled;
  }
  function selectDiscoveryProvider() {
    discoveryView++;
    const provider=discoveryProviders.find(item=>item.id===$('discovery-provider').value);
    $('discovery-specialty').replaceChildren();
    $('discovery-results').replaceChildren();
    if(!provider)return;
    for(const topic of provider.topics){const option=element('option',topic.label);option.value=topic.id;$('discovery-specialty').append(option);}
  }
  async function loadDiscoveryCatalog() {
    const expected=generation, data=await api('/knowledge/discovery/catalog');
    if(generation!==expected)return;
    discoveryProviders=data.providers;
    discoveryEnabled=data.enabled === true;
    $('discovery-provider').replaceChildren();
    for(const provider of discoveryProviders){const option=element('option',provider.label);option.value=provider.id;$('discovery-provider').append(option);}
    selectDiscoveryProvider();
    updateDiscoveryControls();
    $('discovery-status').textContent=discoveryEnabled?'Select a fixed research topic.':'Public metadata lookup is disabled by the development operator.';
    $('genomics-resources').replaceChildren();
    for(const resource of data.resources){const row=element('p');const link=sourceLink(resource.url);link.textContent=resource.name;row.append(link,document.createTextNode(' — '+resource.notice));$('genomics-resources').append(row);}
  }
  function comparisonControl(row,provider,item,expected,sourceOverride=null,detailGeneration=null,expectedView=null) {
    const linked=(sourceOverride?[sourceOverride]:loadedSources).find(source=>source.status==='approved' && source.url===item.url
      && source.discovery_provenance?.provider===provider && source.discovery_provenance.record.id===item.id);
    if(!linked)return;
    if(provider==='clinvar'&&linked.discovery_provenance.record.vcv_accession_version_reported&&!item.vcv_accession_version_reported){
      row.appendChild(element('p','This approved source has EFetch version provenance. Confirm the candidate version before comparison.'));
      return;
    }
    const oldHash=linked.discovery_provenance.record.metadata_sha256;
    const changed=oldHash!==item.metadata_sha256;
    const safetyConcern=provider==='pubmed'&&!!(item.linked_publication_notices_reported?.length||item.publication_type_concerns_reported?.length);
    const versionConcern=provider==='clinvar'&&!!item.vcv_accession_version_reported;
    const trialConcern=provider==='clinicaltrials';
    const block=element('section');
    block.appendChild(element('h4','Compare with approved source version '+linked.version));
    block.appendChild(element('p',(changed?'Metadata fingerprint changed.':'Metadata fingerprint matches.')+
      ' This is not a content, rights, clinical currency or retraction finding.'));
    block.appendChild(element('p','Stored metadata SHA-256: '+oldHash,'meta'));
    const label=element('label',undefined,'checkbox'),check=element('input');check.type='checkbox';
    label.append(check,document.createTextNode(' Record this observation. If the metadata changed, revoke this exact approved version from active retrieval. '+(safetyConcern?'A recorded PubMed safety concern also withdraws approved versions of the same PMID at recognized PubMed URLs and blocks ordinary reapproval.':versionConcern?'A confirmed changed ClinVar version observation also withdraws approved aliases of the same recognized variation and requires version-confirmed replacement.':trialConcern?'A confirmed changed trial observation also withdraws approved aliases of the same recognized NCT record and requires a new review with current discovery at the canonical URL.':'A new reviewed excerpt is required.')));
    block.appendChild(label);
    const button=element('button','Record metadata comparison');button.type='button';button.disabled=true;
    let busy=false,recorded=false;
    check.addEventListener('change',()=>{button.disabled=busy||recorded||!check.checked;});
    button.addEventListener('click',()=>action(async()=>{
      if(generation!==expected||(detailGeneration!==null&&sourceGeneration!==detailGeneration)||(expectedView!==null&&discoveryView!==expectedView)||!check.checked||busy||recorded)return;
      busy=true;button.disabled=true;
      try {
        const result=await api(`/knowledge/sources/${linked.id}/observations`,{
          version_sha256:linked.version_sha256,discovery_receipt:item.discovery_receipt,confirm_quarantine_if_changed:true
        });
        if(generation!==expected)return;
        recorded=true;
        if(result.status!=='approved')clearSearch();
        if(detailGeneration===null||sourceGeneration===detailGeneration){sourceGeneration++;$('source-detail').replaceChildren();}
        await loadSources();
        if(generation!==expected)return;
        status(result.observation.outcome==='metadata_changed_quarantined'
          ? 'Changed metadata recorded; approved version revoked from active retrieval. '+(safetyConcern?'Recorded PubMed safety concerns block ordinary reapproval across recognized PubMed URLs. '+(result.identity_alias_withdrawals||0)+' additional approved versions withdrawn.':versionConcern?'Submit a new version-confirmed authorized excerpt. '+(result.identity_alias_withdrawals||0)+' additional approved versions withdrawn.':trialConcern?'Submit and review a new authorized excerpt at the canonical NCT URL with current discovery. '+(result.identity_alias_withdrawals||0)+' additional approved versions withdrawn.':'Submit and review a new authorized excerpt.')
          : result.status!=='approved'
            ? 'Metadata comparison already recorded; this source is no longer approved for active retrieval.'
            : 'Metadata comparison recorded. Matching metadata does not establish content currency or clinical validity.');
      } finally {busy=false;button.disabled=recorded||!check.checked;}
    }));
    block.appendChild(button);row.appendChild(block);
  }
  function exactSourceControl(holder,source,detailGeneration,session,linkedNotices=false) {
    const provider=source.discovery_provenance.provider;
    const config=linkedNotices?['Exact PubMed linked-notice check','Check linked publication notices','Inspect NLM-reported citation relationships for this stored PMID. Missing notices do not establish clearance. Recording a changed positive safety observation holds the source from ordinary reapproval.','pubmed-notices-check']:{
      pubmed:['Exact PubMed publication-type check','Check this stored PMID','Check the stored PMID, even if it no longer appears in topic discovery. The lookup reveals metadata only; a missing notice does not establish source currency.','pubmed-check'],
      clinvar:['Exact ClinVar variation check','Check this stored ClinVar variation','Check the stored variation identifier. Reported accession metadata is not a classification, source withdrawal or patient-specific interpretation.','registry-check'],
      clinicaltrials:['Exact ClinicalTrials.gov study check','Check this stored NCT identifier','Check the stored study identifier. Reported status and results availability are not proof of safety, efficacy, approval or eligibility. An unavailable study does not establish withdrawal.','registry-check'],
    }[provider];
    if(!config)return;
    const block=element('section');
    block.appendChild(element('h4',config[0]));
    block.appendChild(element('p',config[2]));
    const button=element('button',config[1]);button.type='button';
    button.disabled=!discoveryEnabled;
    const output=element('div');block.append(button,output);holder.appendChild(block);
    button.addEventListener('click',()=>action(async()=>{
      if(!discoveryEnabled||discoveryBusy||sourceGeneration!==detailGeneration||generation!==session)return;
      discoveryBusy=true;button.disabled=true;updateDiscoveryControls();output.replaceChildren();
      try {
        const data=await api(`/knowledge/sources/${source.id}/${config[3]}`,{version_sha256:source.version_sha256});
        if(sourceGeneration!==detailGeneration||generation!==session)return;
        const item=data.records?.[0];
        if(data.observation_only!==true||data.provider!==provider||data.specialty!==source.discovery_provenance.topic||data.indexed!==false||data.clinical_evidence!==false
            ||data.records?.length!==1||item?.id!==source.discovery_provenance.record.id||item.url!==source.url
            ||typeof item.discovery_receipt!=='string'||!/^[A-Za-z0-9_-]{43}$/.test(item.discovery_receipt))
          throw new Error('Unexpected exact metadata response; no observation displayed.');
        const links=item.linked_publication_notices_reported;
        if(linkedNotices&&links!==undefined&&(!Array.isArray(links)||links.length>30||links.some(link=>
          !link||typeof link.relation!=='string'||(link.pmid===null?link.url!==null:
            typeof link.pmid!=='string'||!/^[1-9][0-9]{0,11}$/.test(link.pmid)||link.pmid===item.id||link.url!=='https://pubmed.ncbi.nlm.nih.gov/'+link.pmid+'/'))))
          throw new Error('Unexpected linked notice metadata; no observation displayed.');
        output.appendChild(element('p',data.notice+' Retrieved '+data.retrieved_at+'.'));
        output.appendChild(element('h4',item.title));
        output.appendChild(sourceLink(item.url));
        if(provider==='pubmed'){
          output.appendChild(element('p','Reported publication types: '+item.publication_types_reported.join(', ')));
          if(item.status==='excluded_publication_type_concern')
            output.appendChild(element('p','Publication-type concern reported by PubMed: '+item.publication_type_concerns_reported.join(', ')+'. Review the original record; no automated clinical determination.','warning'));
        }
        if(linkedNotices){
          if(!links?.length)output.appendChild(element('p','No selected citation relationships were reported in this response. This does not establish clearance.'));
          else{
            output.appendChild(element('p','Source-reported linked notices or corrections — review required. Not a clinical determination.','warning'));
            for(const link of links){
              const row=element('p','NLM relation: '+link.relation+' · ');
              if(link.pmid===null)row.append(document.createTextNode('Related PMID not supplied.'));
              else{const a=sourceLink(link.url);a.textContent='Open related PMID '+link.pmid;row.append(a);}
              output.appendChild(row);
            }
          }
        }
        if(provider==='clinvar')output.appendChild(element('p','Accession reported: '+(item.accession_reported||'Unavailable')+
          ' · VCV version from EFetch: '+(item.vcv_accession_version_reported||'Not checked')+' · Original record and classification review required.'));
        if(provider==='clinicaltrials')output.appendChild(element('p','Registry-reported status: '+item.overall_status_reported+' · Last update: '+(item.last_update_post_date_reported||'Unavailable')+' · Results reported: '+(typeof item.has_results_reported!=='boolean'?'Unknown':item.has_results_reported?'Yes':'No')));
        output.appendChild(element('p','Observed metadata SHA-256: '+item.metadata_sha256,'meta'));
        comparisonControl(output,provider,item,session,source,detailGeneration);
      } finally {
        discoveryBusy=false;button.disabled=!discoveryEnabled;updateDiscoveryControls();
      }
    }));
  }
  function clinvarVersionControl(row,item,expected,view,topic) {
    const button=element('button','Confirm latest VCV version');button.type='button';
    const output=element('div');row.append(button,output);
    button.addEventListener('click',()=>action(async()=>{
      if(!discoveryEnabled||discoveryBusy||generation!==expected||discoveryView!==view)return;
      discoveryBusy=true;button.disabled=true;updateDiscoveryControls();output.replaceChildren();
      try {
        const data=await api('/knowledge/discovery/clinvar/version-candidate',{discovery_receipt:item.discovery_receipt});
        if(generation!==expected||discoveryView!==view)return;
        const candidate=data.records?.[0];
        if(data.provider!=='clinvar'||data.specialty!==topic||data.observation_only===true||data.clinical_evidence!==false||data.indexed!==false
            ||data.records?.length!==1||candidate?.id!==item.id||candidate.url!==item.url
            ||typeof candidate.vcv_accession_version_reported!=='string'||!/^VCV[0-9]{9}\.[1-9][0-9]{0,8}$/.test(candidate.vcv_accession_version_reported)
            ||candidate.vcv_accession_version_reported.split('.')[0]!=='VCV'+item.id.padStart(9,'0')
            ||typeof candidate.discovery_receipt!=='string'||!/^[A-Za-z0-9_-]{43}$/.test(candidate.discovery_receipt)
            ||!Number.isInteger(data.receipt_ttl_seconds)||data.receipt_ttl_seconds<=0)throw new Error('Unexpected ClinVar version response.');
        output.append(element('h4',candidate.title),element('p','VCV version from EFetch: '+candidate.vcv_accession_version_reported+' · '+data.notice),
          element('p','Metadata SHA-256: '+candidate.metadata_sha256,'meta'));
        const bind=element('button','Bind version-confirmed metadata to authorized excerpt');bind.type='button';
        bind.addEventListener('click',()=>action(async()=>{if(generation===expected&&discoveryView===view)attachCandidate('clinvar',candidate,data.receipt_ttl_seconds);}));
        output.appendChild(bind);
        comparisonControl(output,'clinvar',candidate,expected,null,null,view);
      } finally {discoveryBusy=false;button.disabled=false;updateDiscoveryControls();}
    }));
  }
  async function discover() {
    if(!discoveryEnabled || discoveryBusy)return;
    const provider=$('discovery-provider').value, topic=$('discovery-specialty').value;
    if(!discoveryProviders.some(item=>item.id===provider && item.topics.some(entry=>entry.id===topic)))return;
    const expected=generation, view=++discoveryView;
    discoveryBusy=true;updateDiscoveryControls();
    $('discovery-results').replaceChildren();
    $('discovery-status').textContent='Retrieving unreviewed public metadata…';
    try {
      const data=await api('/knowledge/discovery/'+provider,{specialty:topic,limit:10});
      if(generation!==expected)return;
      if(data.provider!==provider || data.specialty!==topic || data.indexed!==false || data.clinical_evidence!==false)throw new Error('Unexpected metadata response; no candidates displayed.');
      $('discovery-status').textContent=data.notice+' Retrieved '+data.retrieved_at+'.';
      if(!data.records.length)$('discovery-results').append(element('p','No review candidates returned.'));
      for(const item of data.records){
        const row=element('article'),link=sourceLink(item.url);link.textContent=item.title;
        const label=provider==='pubmed'?'PMID '+item.pmid:provider==='clinvar'?'ClinVar variation '+item.id:item.id;
        row.append(element('h3',label),link);
        if(provider==='pubmed')row.append(element('p',(item.publication_date_reported||'Date unavailable')+' · '+item.publication_types_reported.join(', ')));
        if(provider==='clinvar')row.append(element('p','Accession reported: '+(item.accession_reported||'Unavailable')+' · Original record and classification review required.'));
        if(provider==='clinicaltrials')row.append(element('p','Registry-reported status: '+item.overall_status_reported+' · Last update: '+(item.last_update_post_date_reported||'Unavailable')+' · Results reported: '+(item.has_results_reported===null?'Unknown':item.has_results_reported?'Yes':'No')));
        row.append(element('p','Unreviewed metadata candidate — inspect the original and separately attest reuse permission before submitting an excerpt.'),element('p','Displayed metadata SHA-256: '+item.metadata_sha256,'meta'));
        if (typeof item.discovery_receipt === 'string' && /^[A-Za-z0-9_-]{43}$/.test(item.discovery_receipt)
            && Number.isInteger(data.receipt_ttl_seconds) && data.receipt_ttl_seconds > 0) {
          const bind = element('button','Bind metadata to authorized excerpt'); bind.type='button';
          bind.addEventListener('click',()=>action(async()=>{if(generation===expected&&discoveryView===view)attachCandidate(provider,item,data.receipt_ttl_seconds);}));
          row.appendChild(bind);
          comparisonControl(row,provider,item,expected,null,null,view);
          if(provider==='clinvar')clinvarVersionControl(row,item,expected,view,topic);
        }
        $('discovery-results').append(row);
      }
      if(data.excluded.length)$('discovery-results').append(element('p',data.excluded.length+' incomplete, malformed, duplicate or concern results excluded.'));
    } catch(error) {
      if(generation!==expected)return;
      $('discovery-status').textContent='Discovery unavailable; no evidence was indexed.';
      throw error;
    } finally {
      discoveryBusy=false;updateDiscoveryControls();
    }
  }
  function bindForm(id, fn) {
    $(id).addEventListener('submit', event => {
      event.preventDefault();
      const buttons = Array.from($(id).querySelectorAll('button'));
      buttons.forEach(button => { button.disabled = true; });
      action(fn).finally(() => buttons.forEach(button => { button.disabled = false; }));
    });
  }
  async function boot() {
    bindForm('source-form', intake); bindForm('search-form', search); bindForm('term-form', saveTerm);
    $('discovery-form').addEventListener('submit',event=>{event.preventDefault();action(discover);});
    $('discovery-provider').addEventListener('change',selectDiscoveryProvider);
    $('discovery-specialty').addEventListener('change',()=>{discoveryView++;$('discovery-results').replaceChildren();});
    $('clear-provenance').addEventListener('click', clearBinding);
    $('packet-add').addEventListener('click',()=>action(enqueueExcerpt));
    $('packet-confirm').addEventListener('change',renderPacket);
    $('packet-save').addEventListener('click',()=>action(savePacket));
    $('packet-clear').addEventListener('click',()=>{if(packetBusy)return;packet=[];$('packet-confirm').checked=false;renderPacket();});
    $('packet-history-refresh').addEventListener('click',()=>action(()=>loadPacketHistory()));
    $('packet-history-older').addEventListener('click',()=>{if(packetHistoryBefore!==null)action(()=>loadPacketHistory(packetHistoryBefore));});
    renderPacket();
    $('scope-provider').addEventListener('change',()=>{clearSearch();selectScopeProvider();});
    $('scope-topic').addEventListener('change',()=>{clearSearch();updateScopeSummary();});
    $('refresh').addEventListener('click', () => {clearSearch();action(loadSources);});
    const user = await api('/session');
    $('account').textContent = `${user.username} · ${user.tenant} · ${user.role}`;
    if (user.role !== 'clinician') throw new Error('This reviewed evidence workspace requires a clinician role.');
    $('workspace').hidden = false;
    await loadSources(); await loadDiscoveryCatalog();
  }
  action(boot);
})();
