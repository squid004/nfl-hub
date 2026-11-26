'use strict';

// Owner sign-in (Google, through Supabase Auth). Anyone can still READ the hub; the database
// decides who can write (supabase/auth.sql, applied separately). This file only handles the
// session, the header control, a read-only mode that hides the edit controls for visitors, and
// toasts for blocked or failed writes.
//
// ENFORCE controls the read-only mode (a cosmetic layer -- the database is the real lock). It is
// false until Google sign-in works end to end, otherwise the page would hide its own pick buttons
// from the owner. Flip it to true (and bump the ?v= stamp) once you can sign in, BEFORE running
// supabase/auth.sql.
const Auth = {
  ENFORCE: true,
  session: null,
  isOwner: false,
  // An approved picker (supabase/pickers.sql): may make their own Moneyline gut + final picks,
  // saved to player_pick, but is otherwise view-only.
  isPicker: false,
  _role: 'none',

  async init() {
    const sb = DB._sb;
    if (!sb || !sb.auth) return;
    const { data } = await sb.auth.getSession();
    await this._set(data && data.session);
    sb.auth.onAuthStateChange((_event, session) => { this._set(session).then(() => this.render()); });
    this.render();
    document.body.addEventListener('click', e => {
      const b = e.target.closest('button[data-auth]');
      if (!b) return;
      if (b.dataset.auth === 'signin') this.signIn();
      if (b.dataset.auth === 'signout') this.signOut();
    });
  },

  async _set(session) {
    this.session = session || null;
    this.isOwner = false;
    if (!this.session) return;
    // Once supabase/auth.sql has run, only the user in app_owner may write. Before that the table
    // doesn't exist (the query errors) and a signed-in user is treated as the owner.
    try {
      const { data, error } = await DB._sb.from('app_owner').select('user_id').eq('user_id', this.session.user.id).maybeSingle();
      this.isOwner = error ? true : !!data;
    } catch { this.isOwner = true; }
    this.isPicker = false;
    if (!this.isOwner) {
      // Unlike app_owner, a missing picker table (pickers.sql not run yet) means "not a picker".
      try {
        const { data, error } = await DB._sb.from('picker').select('user_id').eq('user_id', this.session.user.id).maybeSingle();
        this.isPicker = !error && !!data;
      } catch { this.isPicker = false; }
    }
  },

  // True if the page should offer edit controls.
  canWrite() { return !this.ENFORCE || (!!this.session && this.isOwner); },

  // A signed-in approved picker who is not the owner: their Moneyline picks go to player_pick.
  pickerMode() { return !!this.session && !this.canWrite() && this.isPicker; },

  // True if the Moneyline pick / gut-pick buttons should work for this visitor.
  canPick() { return this.canWrite() || this.pickerMode(); },

  _roleNow() { return this.canWrite() ? 'owner' : (this.pickerMode() ? 'picker' : 'none'); },

  async signIn() {
    const { error } = await DB._sb.auth.signInWithOAuth({
      provider: 'google',
      options: { redirectTo: window.location.origin + window.location.pathname },
    });
    if (error) Toast.show('Sign-in failed: ' + error.message, 'bad');
  },

  async signOut() {
    await DB._sb.auth.signOut();
  },

  render() {
    const box = document.getElementById('auth-box');
    if (box) {
      box.innerHTML = this.session
        ? `<span class="small muted" title="${esc(this.session.user.email || '')}">${this.isOwner ? 'Owner' : (this.isPicker ? 'Picker' : 'Signed in (not owner)')}</span>
           <button data-auth="signout" class="small">Sign out</button>`
        : `<button data-auth="signin" class="small">Sign in with Google</button>`;
    }
    document.body.classList.toggle('read-only', !this.canWrite());
    document.body.classList.toggle('can-pick', this.canPick());
    const note = document.getElementById('read-only-note');
    if (note) note.hidden = this.canPick();
    // The page loaded before sign-in resolved (or the role changed): reload so the Moneyline
    // cards show this visitor's own picks (pickers) instead of the owner's, or vice versa.
    const role = this._roleNow();
    if (role !== this._role) {
      this._role = role;
      if (typeof App !== 'undefined' && App._ctx) App.reload(true);
    }
  },

  // Gate for every click that writes. Returns true if allowed; otherwise explains why.
  guard() {
    if (this.canWrite()) return true;
    Toast.show(this.session ? 'This account is not the owner of this hub.' : 'Sign in to edit.', 'warn');
    return false;
  },

  // Gate for Moneyline pick / gut-pick clicks: the owner or an approved picker.
  guardPick() {
    if (this.canPick()) return true;
    Toast.show(this.session ? 'This account is not approved to make picks.' : 'Sign in to pick.', 'warn');
    return false;
  },
};

// Minimal toast: used for blocked/failed writes instead of alert().
const Toast = {
  show(msg, kind = 'info') {
    let host = document.getElementById('toast-host');
    if (!host) {
      host = document.createElement('div');
      host.id = 'toast-host';
      document.body.appendChild(host);
    }
    const t = document.createElement('div');
    t.className = `toast ${kind}`;
    t.textContent = msg;
    host.appendChild(t);
    setTimeout(() => t.remove(), 6000);
  },
};
