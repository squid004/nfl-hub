-- Approved pickers: other Google sign-ins that may make their own Moneyline gut + final picks.
-- Run once in the Supabase SQL editor (after auth.sql). Safe to re-run.
--
-- What this enforces in the database (the page only mirrors it):
--   * Only accounts listed in `picker` can write, and only their own rows.
--   * Picks can be written only before the game's kickoff (game.kickoff).
--   * The gut pick is write-once: after it is saved, updates cannot change it.
--   * Pick times come from the server clock, not the browser.
--   * Before kickoff a pick is visible only to the person who made it (and the owner);
--     after kickoff it is visible to everyone, like the rest of the hub.
--
-- Add a picker (they must have signed in once so they exist in Authentication > Users):
--   insert into picker (user_id, display_name)
--   select id, 'Display Name' from auth.users where email = 'their.email@gmail.com';
-- Remove one:  delete from picker where user_id = (select id from auth.users where email = '...');
--
-- ROLLBACK:  drop table if exists player_pick; drop table if exists picker;
--            drop function if exists is_picker(); drop function if exists player_pick_guard();

-- 1. Who may pick.
create table if not exists picker (
  user_id      uuid primary key references auth.users (id) on delete cascade,
  display_name text,
  added_at     timestamptz not null default now()
);
alter table picker enable row level security;

create or replace function is_picker() returns boolean
language sql stable security definer set search_path = public as $$
  select exists (select 1 from picker where user_id = auth.uid());
$$;

-- A signed-in user may read only their own picker row (the page uses it to know it may pick).
-- Nobody can write it through the API; seed it from this editor.
drop policy if exists "picker reads self" on picker;
create policy "picker reads self" on picker for select to authenticated using (user_id = auth.uid());
revoke all on picker from anon, authenticated;
grant select on picker to authenticated;
grant select, insert, update, delete on picker to service_role;

-- 2. One row per picker per game: the blind gut call and the final pick.
create table if not exists player_pick (
  user_id     uuid not null default auth.uid() references auth.users (id) on delete cascade,
  season      int  not null,
  week        int  not null,
  game_id     text not null,
  gut_pick    text,              -- team abbreviation, first blind click; never changes once set
  gut_spread  real,              -- home spread when the gut pick was made
  gut_at      timestamptz,
  final_pick  text,              -- team abbreviation; may change until kickoff
  final_spread real,             -- home spread when the final pick was last changed
  final_at    timestamptz,
  primary key (user_id, game_id)
);
create index if not exists player_pick_week on player_pick (season, week);
alter table player_pick enable row level security;

-- Server-side stamps, write-once gut pick, and identity columns that never move.
create or replace function player_pick_guard() returns trigger
language plpgsql set search_path = public as $$
begin
  if tg_op = 'INSERT' then
    new.gut_at   := case when new.gut_pick   is not null then now() end;
    new.final_at := case when new.final_pick is not null then now() end;
    return new;
  end if;
  new.user_id := old.user_id; new.game_id := old.game_id; new.season := old.season; new.week := old.week;
  if old.gut_pick is not null then
    new.gut_pick := old.gut_pick; new.gut_spread := old.gut_spread; new.gut_at := old.gut_at;
  elsif new.gut_pick is not null then
    new.gut_at := now();
  end if;
  if new.final_pick is distinct from old.final_pick then
    new.final_at := now();
  else
    new.final_spread := old.final_spread; new.final_at := old.final_at;
  end if;
  return new;
end $$;
drop trigger if exists player_pick_guard on player_pick;
create trigger player_pick_guard before insert or update on player_pick
  for each row execute function player_pick_guard();

-- Read: your own rows any time; the owner sees everything; everyone sees a pick once its game has kicked off.
drop policy if exists "read own or after kickoff" on player_pick;
create policy "read own or after kickoff" on player_pick for select to anon, authenticated using (
  user_id = auth.uid()
  or is_owner()
  or exists (select 1 from game g where g.game_id = player_pick.game_id and g.kickoff <= now())
);

-- Write: approved pickers, own rows only, before kickoff. No deletes through the API.
drop policy if exists "picker inserts own before kickoff" on player_pick;
create policy "picker inserts own before kickoff" on player_pick for insert to authenticated with check (
  user_id = auth.uid() and is_picker()
  and exists (select 1 from game g where g.game_id = player_pick.game_id and g.kickoff > now())
);
drop policy if exists "picker updates own before kickoff" on player_pick;
create policy "picker updates own before kickoff" on player_pick for update to authenticated
  using (user_id = auth.uid() and is_picker()
         and exists (select 1 from game g where g.game_id = player_pick.game_id and g.kickoff > now()))
  with check (user_id = auth.uid() and is_picker());

revoke all on player_pick from anon, authenticated;
grant select on player_pick to anon, authenticated;
grant insert, update on player_pick to authenticated;
grant select, insert, update, delete on player_pick to service_role;
