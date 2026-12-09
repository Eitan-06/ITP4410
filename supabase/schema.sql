-- ReorderDesk database schema. Run once in the Supabase SQL editor (Dashboard → SQL Editor → New query).
-- Row Level Security is ON with no public policies: only the server-side secret key used by the app
-- can read or write. Never put that key in browser code.

create table if not exists cycles (
  id               uuid primary key default gen_random_uuid(),
  run_key          text unique not null,          -- local run id (timestamp), used for upserts
  store_name       text not null,
  cycle_date       date not null,
  status           text not null default 'approved',
  ai_model         text,
  metrics          jsonb,
  review_summary   text,
  created_at       timestamptz not null default now(),
  updated_at       timestamptz not null default now()
);

create table if not exists purchase_orders (
  id                 bigint generated always as identity primary key,
  cycle_id           uuid not null references cycles(id) on delete cascade,
  po_id              text not null,
  supplier_id        text not null,
  supplier_name      text not null,
  supplier_email     text,
  requested_delivery date,
  total_value        numeric(12,2) not null,
  status             text not null,               -- APPROVED | REJECTED | PENDING
  flags              jsonb not null default '[]',
  lines              jsonb not null default '[]',
  unique (cycle_id, po_id)
);

create table if not exists ai_reviews (
  id              bigint generated always as identity primary key,
  cycle_id        uuid not null references cycles(id) on delete cascade,
  po_id           text not null,
  source          text not null,                  -- AI | Rules
  decision        text not null,                  -- approve | approve_with_changes | hold | reject
  confidence      text,
  summary         text,
  risks           jsonb not null default '[]',
  changes         jsonb not null default '[]',
  planner_action  text,                           -- approve | reject | pending
  agreed          boolean,
  unique (cycle_id, po_id)
);

create table if not exists email_drafts (
  id        bigint generated always as identity primary key,
  cycle_id  uuid not null references cycles(id) on delete cascade,
  po_id     text not null,
  kind      text not null,                        -- order | followup
  to_email  text,
  source    text,                                 -- AI | template
  body      text not null
);

create table if not exists guardrail_events (
  id         bigint generated always as identity primary key,
  cycle_id   uuid not null references cycles(id) on delete cascade,
  step       int,
  guardrail  text,
  detail     text
);

create table if not exists ai_calls (
  id             bigint generated always as identity primary key,
  cycle_id       uuid not null references cycles(id) on delete cascade,
  purpose        text,
  step           int,
  model          text,
  ok             boolean,
  input_tokens   int,
  output_tokens  int,
  cached_tokens  int,
  cost_usd       numeric(10,6),
  seconds        numeric(8,2),
  error          text
);

-- for databases created before these columns existed
alter table ai_calls add column if not exists cached_tokens int;
alter table ai_calls add column if not exists cost_usd numeric(10,6);

create index if not exists purchase_orders_cycle_idx on purchase_orders(cycle_id);
create index if not exists ai_reviews_cycle_idx on ai_reviews(cycle_id);
create index if not exists email_drafts_cycle_idx on email_drafts(cycle_id);
create index if not exists guardrail_events_cycle_idx on guardrail_events(cycle_id);
create index if not exists ai_calls_cycle_idx on ai_calls(cycle_id);
create index if not exists cycles_created_idx on cycles(created_at desc);

alter table cycles           enable row level security;
alter table purchase_orders  enable row level security;
alter table ai_reviews       enable row level security;
alter table email_drafts     enable row level security;
alter table guardrail_events enable row level security;
alter table ai_calls         enable row level security;
