"""Synthetic, internal clinician referral worklist; never delivers to outside services.

Referral assignment does not grant chart access. Every participant operation
rechecks existing chart authorization, membership, role and tenant. A result
is clinician-entered, retained in the referral, and not automatically published
to a patient chart, external service or clinical decision system.
"""
from datetime import datetime, timezone
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import text

from database import execute_sqlite_script
from dev_portal import _require_synthetic
from dev_account import session_active

SCHEMA = """
CREATE TABLE IF NOT EXISTS dev_referrals (
 id INTEGER PRIMARY KEY AUTOINCREMENT,
 tenant TEXT NOT NULL,
 patient_id INTEGER NOT NULL REFERENCES dev_patients(id),
 sender_id INTEGER NOT NULL REFERENCES dev_users(id),
 recipient_id INTEGER NOT NULL REFERENCES dev_users(id),
 request_id TEXT NOT NULL,
 specialty TEXT NOT NULL,
 reason TEXT NOT NULL,
 status TEXT NOT NULL CHECK(status IN ('pending','accepted','declined','cancelled','completed')),
 version INTEGER NOT NULL CHECK(version>0),
 result TEXT,
 created_at TEXT NOT NULL,
 updated_at TEXT NOT NULL,
 UNIQUE(tenant,sender_id,request_id),
 CHECK(sender_id<>recipient_id),
 CHECK((status='completed' AND result IS NOT NULL) OR (status<>'completed' AND result IS NULL))
);
CREATE INDEX IF NOT EXISTS dev_referral_outgoing ON dev_referrals(tenant,sender_id,id);
CREATE INDEX IF NOT EXISTS dev_referral_incoming ON dev_referrals(tenant,recipient_id,id);
CREATE TABLE IF NOT EXISTS dev_referral_events (
 referral_id INTEGER NOT NULL REFERENCES dev_referrals(id),
 version INTEGER NOT NULL,
 actor_id INTEGER NOT NULL REFERENCES dev_users(id),
 action TEXT NOT NULL CHECK(action IN ('create','accept','decline','cancel','complete')),
 note TEXT,
 recorded_at TEXT NOT NULL,
 PRIMARY KEY(referral_id,version)
);
"""


def now():
    return datetime.now(timezone.utc).isoformat()


def init_referral_schema(engine):
    _require_synthetic(engine)
    with engine.begin() as c:
        c.exec_driver_sql('BEGIN IMMEDIATE')
        execute_sqlite_script(c, SCHEMA)


class Input(BaseModel):
    model_config = ConfigDict(extra='forbid', str_strip_whitespace=True)


class ReferralIn(Input):
    patient_id: int = Field(gt=0, strict=True)
    recipient_id: int = Field(gt=0, strict=True)
    request_id: str = Field(min_length=16, max_length=80, pattern=r'^[a-zA-Z0-9_-]+$')
    specialty: str = Field(min_length=1, max_length=120)
    reason: str = Field(min_length=1, max_length=4000)


class TransitionIn(Input):
    action: Literal['accept','decline','cancel','complete']
    expected_version: int = Field(gt=0, strict=True)
    note: str | None = Field(default=None, min_length=1, max_length=12000)


TRANSITIONS = {
    'accept': ('recipient', ('pending',), 'accepted'),
    'decline': ('recipient', ('pending',), 'declined'),
    'cancel': ('sender', ('pending','accepted'), 'cancelled'),
    'complete': ('recipient', ('accepted',), 'completed'),
}


def install_referrals(app, ctx):
    router = APIRouter(prefix='/api/dev/referrals', dependencies=[Depends(ctx.same_origin_json)])

    def active_clinician(c, user_id, tenant):
        row = c.execute(text("""SELECT id,tenant,username,role FROM dev_users
             WHERE id=:u AND tenant=:t AND role='clinician' AND active=1"""),
             {'u':user_id,'t':tenant}).mappings().first()
        return dict(row) if row else None

    def require_active(c, request, user):
        # Recheck the exact session inside the same transaction as access and
        # audit/update, after acquiring the SQLite writer lock.
        if not session_active(c, request, user):
            raise HTTPException(401,'Session expired or revoked.')

    def scoped(c, identifier, user):
        row = c.execute(text("""SELECT * FROM dev_referrals WHERE id=:id
            AND tenant=:t AND (sender_id=:u OR recipient_id=:u)"""),
            {'id':identifier,'t':user['tenant'],'u':user['id']}).mappings().first()
        if not row or not ctx.can_access_patient(c,row['patient_id'],user):
            raise HTTPException(404,'Referral not found.')
        return dict(row)

    def allowed_actions(row, user):
        relation = 'sender' if row['sender_id']==user['id'] else 'recipient'
        return [action for action,(actor,states,_) in TRANSITIONS.items()
                if relation == actor and row['status'] in states]

    def serialize(row, user, include_content=False):
        result = {key:row[key] for key in ('id','patient_id','sender_id','recipient_id',
                  'specialty','status','version','created_at','updated_at')}
        result.update(direction='outgoing' if row['sender_id']==user['id'] else 'incoming',
                      allowed_actions=allowed_actions(row,user),
                      external_delivery_confirmed=False,
                      clinical_publication_status='not_published_to_chart')
        if include_content:
            result.update(reason=row['reason'],result=row['result'])
        return result

    def record_event(c, referral_id, version, user, action, note, timestamp):
        c.execute(text("""INSERT INTO dev_referral_events
          (referral_id,version,actor_id,action,note,recorded_at)
          VALUES (:id,:v,:u,:a,:n,:at)"""),
          {'id':referral_id,'v':version,'u':user['id'],'a':action,'n':note,'at':timestamp})
        ctx.audit(c,user,'referral_'+action,'referral',referral_id)

    @router.get('/eligible-clinicians/{patient_id}')
    def eligible(patient_id:int,request:Request,user=Depends(ctx.clinician)):
        with ctx.engine.begin() as c:
            c.exec_driver_sql('BEGIN IMMEDIATE')
            require_active(c,request,user)
            ctx.patient_for(c,patient_id,user)
            candidates=c.execute(text("""SELECT id,tenant,username,role FROM dev_users
                WHERE tenant=:t AND role='clinician' AND active=1 AND id<>:u
                ORDER BY username,id"""),{'t':user['tenant'],'u':user['id']}).mappings()
            result=[{'id':v['id'],'username':v['username']} for v in candidates
                    if ctx.can_access_patient(c,patient_id,dict(v))]
            ctx.audit(c,user,'list_referral_eligible_clinicians','patient',patient_id)
            return result

    @router.get('')
    def listing(request:Request,before_id:int|None=Query(default=None,gt=0),
                limit:int=Query(default=50,ge=1,le=100),user=Depends(ctx.clinician)):
        with ctx.engine.begin() as c:
            c.exec_driver_sql('BEGIN IMMEDIATE')
            require_active(c,request,user)
            # Query only current participant rows, then reuse the canonical chart
            # authorization decision rather than duplicate its expiration policy.
            # Cursor refers to scanned participant rows, not an unrestricted global queue.
            rows=c.execute(text("""SELECT * FROM dev_referrals WHERE tenant=:t
                 AND (sender_id=:u OR recipient_id=:u)
                 AND (:before IS NULL OR id<:before) ORDER BY id DESC LIMIT :lim"""),
                {'t':user['tenant'],'u':user['id'],'before':before_id,'lim':limit}).mappings().all()
            result=[serialize(v,user) for v in rows if ctx.can_access_patient(c,v['patient_id'],user)]
            ctx.audit(c,user,'list_referrals','referral')
            return {'items':result,'next_before_id':rows[-1]['id'] if len(rows)==limit else None}

    @router.post('',status_code=201)
    def create(body:ReferralIn,response:Response,request:Request,user=Depends(ctx.clinician)):
        if body.recipient_id==user['id']:
            raise HTTPException(422,'Choose a different authorized clinician.')
        with ctx.engine.begin() as c:
            c.exec_driver_sql('BEGIN IMMEDIATE')
            require_active(c,request,user)
            ctx.patient_for(c,body.patient_id,user)
            recipient=active_clinician(c,body.recipient_id,user['tenant'])
            if not recipient or not ctx.can_access_patient(c,body.patient_id,recipient):
                raise HTTPException(404,'Recipient is not currently authorized for this chart.')
            previous=c.execute(text("""SELECT * FROM dev_referrals
                WHERE tenant=:t AND sender_id=:u AND request_id=:r"""),
                {'t':user['tenant'],'u':user['id'],'r':body.request_id}).mappings().first()
            if previous:
                if any(previous[k]!=getattr(body,k) for k in ('patient_id','recipient_id','specialty','reason')):
                    raise HTTPException(409,'Request identifier was reused with different content.')
                response.status_code=200
                return serialize(previous,user,True)
            timestamp=now()
            identifier=c.execute(text("""INSERT INTO dev_referrals
                (tenant,patient_id,sender_id,recipient_id,request_id,specialty,reason,
                 status,version,created_at,updated_at)
                VALUES(:t,:p,:u,:r,:k,:s,:reason,'pending',1,:at,:at)"""),
                {'t':user['tenant'],'p':body.patient_id,'u':user['id'],'r':body.recipient_id,
                 'k':body.request_id,'s':body.specialty,'reason':body.reason,'at':timestamp}).lastrowid
            record_event(c,identifier,1,user,'create',None,timestamp)
            return serialize(scoped(c,identifier,user),user,True)

    @router.get('/{identifier}')
    def detail(identifier:int,request:Request,user=Depends(ctx.clinician)):
        with ctx.engine.begin() as c:
            c.exec_driver_sql('BEGIN IMMEDIATE')
            require_active(c,request,user)
            row=scoped(c,identifier,user)
            result=serialize(row,user,True)
            result['events']=[dict(v) for v in c.execute(text("""SELECT version,actor_id,action,note,
                recorded_at FROM dev_referral_events WHERE referral_id=:id ORDER BY version"""),
                {'id':identifier}).mappings()]
            ctx.audit(c,user,'read_referral','referral',identifier)
            return result

    @router.post('/{identifier}/transition')
    def transition(identifier:int,body:TransitionIn,request:Request,user=Depends(ctx.clinician)):
        if body.action=='accept' and body.note is not None:
            raise HTTPException(422,'Acceptance does not include a result or note.')
        if body.action!='accept' and not body.note:
            raise HTTPException(422,'A clinician-entered reason or consultation result is required.')
        with ctx.engine.begin() as c:
            c.exec_driver_sql('BEGIN IMMEDIATE')
            require_active(c,request,user)
            row=scoped(c,identifier,user)
            actor,states,target=TRANSITIONS[body.action]
            if row[actor+'_id']!=user['id']:
                raise HTTPException(403,'Only the assigned participant can perform this action.')
            if row['version']!=body.expected_version or row['status'] not in states:
                raise HTTPException(409,'Referral changed or transition is not available. Refresh before retrying.')
            timestamp=now()
            version=row['version']+1
            updated=c.execute(text("""UPDATE dev_referrals SET status=:s,version=:v,
                 result=:result,updated_at=:at WHERE id=:id AND version=:old AND tenant=:t"""),
                 {'s':target,'v':version,'result':body.note if target=='completed' else None,
                  'at':timestamp,'id':identifier,'old':row['version'],'t':user['tenant']})
            if updated.rowcount!=1:
                raise HTTPException(409,'Referral changed. Refresh before retrying.')
            # Completed result is stored once in the record; metadata/event trail
            # remains append-only via this API without duplicating result text.
            record_event(c,identifier,version,user,body.action,
                         None if target=='completed' else body.note,timestamp)
            return serialize(scoped(c,identifier,user),user,True)

    app.include_router(router)
