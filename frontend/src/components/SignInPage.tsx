import { useState, type FormEvent } from 'react';
import { ArrowLeft, Boxes, Loader2 } from 'lucide-react';
import { signIn } from '../lib/api';

const INPUT =
  'h-11 w-full rounded-lg border border-atlas-line bg-atlas-bg px-3 text-sm text-zinc-100 focus:border-cyan-400 focus:outline-none';

export function SignInPage() {
  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [error, setError] = useState<string | null>(null);
  const [pending, setPending] = useState(false);
  const returnToSettings = new URLSearchParams(window.location.search).get('next') === 'key';

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setPending(true);
    setError(null);
    try {
      await signIn(email.trim(), password);
      window.location.replace(returnToSettings ? '/?settings=key' : '/');
    } catch (failure) {
      setError(failure instanceof Error ? failure.message : 'Could not sign in. Try again.');
      setPending(false);
    }
  }

  return (
    <div className="atlas-grid flex min-h-full flex-col text-zinc-200">
      <header className="flex items-center justify-between gap-4 border-b border-atlas-line bg-atlas-panel px-5 py-3 sm:px-8">
        <a href="/" className="inline-flex items-center gap-2 font-semibold text-zinc-100 focus-visible:outline-2 focus-visible:outline-cyan-400">
          <Boxes aria-hidden="true" className="h-5 w-5 text-cyan-300" />
          ModelAtlas
        </a>
        <a href="/" className="inline-flex items-center gap-2 text-sm text-zinc-400 hover:text-zinc-100 focus-visible:outline-2 focus-visible:outline-cyan-400">
          <ArrowLeft aria-hidden="true" className="h-4 w-4" />
          Back to atlas
        </a>
      </header>
      <main className="flex flex-1 items-center justify-center px-4 py-10 sm:px-8">
        <section aria-labelledby="sign-in-title" className="w-full max-w-sm rounded-xl border border-atlas-line bg-atlas-panel p-6 shadow-2xl shadow-black/50 sm:p-8">
          <h1 id="sign-in-title" className="text-2xl font-semibold tracking-tight text-zinc-100">Sign in</h1>
          <p className="mt-2 text-sm leading-relaxed text-zinc-400">
            Sign in to analyze papers and blogs or use your own LLM provider.
          </p>
          <form onSubmit={submit} className="mt-6 space-y-4">
            <label className="block text-sm font-medium text-zinc-300">
              Email
              <input
                className={'mt-1.5 ' + INPUT}
                type="email"
                autoComplete="username"
                required
                maxLength={254}
                value={email}
                onChange={(event) => setEmail(event.target.value)}
                disabled={pending}
              />
            </label>
            <label className="block text-sm font-medium text-zinc-300">
              Password
              <input
                className={'mt-1.5 ' + INPUT}
                type="password"
                autoComplete="current-password"
                required
                maxLength={128}
                value={password}
                onChange={(event) => setPassword(event.target.value)}
                disabled={pending}
              />
            </label>
            {error ? <p role="alert" className="text-sm leading-relaxed text-rose-300">{error}</p> : null}
            <button
              type="submit"
              disabled={pending}
              className="inline-flex h-11 w-full items-center justify-center gap-2 rounded-lg bg-cyan-400/15 font-medium text-cyan-200 ring-1 ring-inset ring-cyan-400/40 hover:bg-cyan-400/25 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-cyan-400 disabled:opacity-50"
            >
              {pending ? <Loader2 aria-hidden="true" className="h-4 w-4 animate-spin" /> : null}
              Sign in
            </button>
          </form>
        </section>
      </main>
    </div>
  );
}
