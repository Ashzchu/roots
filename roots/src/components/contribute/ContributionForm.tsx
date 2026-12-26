import {
  useEffect,
  useMemo,
  useRef,
  useState,
  type FormEvent,
  type ReactNode,
} from 'react';
import { Link, useSearchParams } from 'react-router-dom';
import { refreshFolklore, stories, useFolkloreVersion } from '../../services/folkloreService';
import { categories, type CategoryId } from '../../map/categories';
import {
  ACCOUNT_BASES,
  CONTRIBUTOR_TYPES,
  EMPTY_VALUES,
  errorCount,
  hasErrors,
  validateContribution,
  type AccountBasis,
  type ContributorType,
  type ContributionValues,
  type FieldErrors,
} from '../../contributions/validation';
import {
  downloadSubmissionCopy,
  submitContribution,
  type SubmissionReceipt,
} from '../../services/contributionService';
import {
  clearDraft,
  createClientRequestId,
  hasDraftContent,
  loadDraft,
  saveDraft,
} from '../../contributions/draft';
import { useAuthUser } from '../../services/authService';
import { useAtlasLocation } from './AtlasLocation';
import { apiGet, apiJson } from '../../services/apiClient';
import type { BackendContributionDetail, BackendContributionListItem } from '../../services/backendTypes';
import SubmissionPreview from './SubmissionPreview';
import './ContributionForm.css';

const BACKEND_TO_FRONTEND_CATEGORY: Record<string, CategoryId> = {
  folktales: 'folklore',
  mythology: 'folklore',
  legends: 'folklore',
  'historical-narratives': 'folklore',
  festivals: 'festivals',
  traditions: 'traditions',
  rituals: 'traditions',
  'cultural-practices': 'cuisine',
  'folk-art': 'arts',
  'music-and-dance': 'arts',
  'oral-histories': 'oral',
};

function draftFromDetail(
  detail: BackendContributionDetail & { location?: BackendContributionListItem['location'] },
): ContributionValues {
  const marker = '\n\n— Translated version —\n';
  const splitAt = detail.text.indexOf(marker);
  const description = splitAt >= 0 ? detail.text.slice(0, splitAt) : detail.text;
  const translatedVersion = splitAt >= 0 ? detail.text.slice(splitAt + marker.length) : '';
  const basis: AccountBasis =
    detail.sourceType === 'observation'
      ? 'witnessed'
      : detail.sourceType === 'document'
        ? 'documentation'
        : 'generational';
  return {
    ...EMPTY_VALUES,
    title: detail.title,
    category: BACKEND_TO_FRONTEND_CATEGORY[detail.category] ?? '',
    country: detail.location?.country ?? '',
    state: detail.location?.state ?? '',
    district: detail.location?.district ?? '',
    village: detail.location?.name ?? '',
    description,
    originalLanguage: detail.language,
    translatedVersion,
    source: detail.sourceLabel ?? '',
    accountBasis: basis,
    contributorName: detail.attribution ?? '',
    attribution: detail.attribution ? 'permitted' : 'withheld',
    declaration: false,
  };
}


function domIdFor(field: string): string {
  return `contribution-${field}`;
}

/* ------------------------------------------------------------------ */
/* Small field shell                                                   */
/* ------------------------------------------------------------------ */

interface FieldProps {
  id: string;
  label: string;
  optional?: boolean;
  hint?: ReactNode;
  error?: string;
  children: ReactNode;
  className?: string;
}

function Field({ id, label, optional, hint, error, children, className = '' }: FieldProps) {
  return (
    <div className={`contribution__field ${className}`.trim()}>
      <label htmlFor={id} className="contribution__label">
        {label}
        {optional && <span className="contribution__optional">Optional</span>}
      </label>
      {hint && (
        <p className="contribution__hint" id={`${id}-hint`}>
          {hint}
        </p>
      )}
      {children}
      {error && (
        <p className="contribution__error" id={`${id}-error`} role="alert">
          {error}
        </p>
      )}
    </div>
  );
}

/* ------------------------------------------------------------------ */
/* The form                                                            */
/* ------------------------------------------------------------------ */

export default function ContributionForm() {
  const catalogueVersion = useFolkloreVersion();
  const [searchParams, setSearchParams] = useSearchParams();
  const editParam = searchParams.get('edit');
  const { user, resolved: authResolved } = useAuthUser();
  const userId = user?.id ?? null;

  const [countries, setCountries] = useState<string[]>();
  useEffect(() => { void apiGet<string[]>('/api/atlas/countries').then(setCountries).catch(() => {}); }, []);
  const countrySuggestions = useMemo(
    () => [...new Set(stories.map((story) => story.country))].sort(),
    [catalogueVersion],
  );
  const languageSuggestions = useMemo(
    () => [...new Set(stories.map((story) => story.language))].sort(),
    [catalogueVersion],
  );
  const [values, setValues] = useState<ContributionValues>(EMPTY_VALUES);
  const [clientRequestId, setClientRequestId] = useState<string>(() => createClientRequestId());
  const [editingId, setEditingId] = useState<string | undefined>(undefined);
  const [draftHydratedFor, setDraftHydratedFor] = useState<string | null>(null);
  const [loadingEdit, setLoadingEdit] = useState(false);

  const atlas = useAtlasLocation(values);
  const [placeNotice, setPlaceNotice] = useState<string | null>(null);
  const [touched, setTouched] = useState<Record<string, boolean>>({});
  const [submitAttempted, setSubmitAttempted] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const submittingRef = useRef(false);

  const [draftInfo, setDraftInfo] = useState<{ savedAt: string } | null>(null);
  const [draftSavedAt, setDraftSavedAt] = useState<string | null>(null);

  const [receipt, setReceipt] = useState<SubmissionReceipt | null>(null);
  const [lastSubmitted, setLastSubmitted] = useState<ContributionValues | null>(null);
  const [serverError, setServerError] = useState<{ message: string; signIn: boolean } | null>(null);
  const errorRef = useRef<HTMLDivElement>(null);

  const formRef = useRef<HTMLFormElement>(null);
  const receiptRef = useRef<HTMLElement>(null);
  const titleInputRef = useRef<HTMLInputElement>(null);

  /* Load either ?edit=<id> from the database or the active user's scoped draft. */
  useEffect(() => {
    if (!authResolved) return;
    const scopeKey = `${userId ?? 'anon'}:${editParam ?? ''}`;
    if (draftHydratedFor === scopeKey) return;

    if (editParam && !user) {
      setServerError({
        message: 'Sign in to load and revise that saved contribution.',
        signIn: true,
      });
      setValues(EMPTY_VALUES);
      setEditingId(undefined);
      setDraftInfo(null);
      setDraftSavedAt(null);
      setDraftHydratedFor(scopeKey);
      return;
    }

    if (editParam && user) {
      let active = true;
      setLoadingEdit(true);
      setServerError(null);
      apiJson<
        BackendContributionDetail & { location?: BackendContributionListItem['location'] }
      >(`/api/contributions/${encodeURIComponent(editParam)}?analysis=false`, {
        credentials: 'include',
      })
        .then((detail) => {
          if (!active) return;
          if (detail.status === 'approved') {
            setServerError({
              message: 'This contribution is already published and cannot be replaced here.',
              signIn: false,
            });
            setValues(EMPTY_VALUES);
            setEditingId(undefined);
          } else {
            setValues(draftFromDetail(detail));
            setEditingId(detail.id);
            setClientRequestId(createClientRequestId());
            setReceipt(null);
          }
          setDraftInfo(null);
          setDraftSavedAt(null);
          setDraftHydratedFor(scopeKey);
        })
        .catch(() => {
          if (!active) return;
          setServerError({
            message: 'Could not load that contribution for revision.',
            signIn: false,
          });
          setDraftHydratedFor(scopeKey);
        })
        .finally(() => {
          if (active) setLoadingEdit(false);
        });
      return () => {
        active = false;
      };
    }

    const stored = loadDraft(userId);
    if (stored) {
      setValues(stored.values);
      setClientRequestId(stored.clientRequestId);
      setEditingId(userId ? stored.editingId : undefined);
      setDraftInfo({ savedAt: stored.savedAt });
    } else {
      setValues(EMPTY_VALUES);
      setClientRequestId(createClientRequestId());
      setEditingId(undefined);
      setDraftInfo(null);
      setDraftSavedAt(null);
    }
    setTouched({});
    setSubmitAttempted(false);
    setReceipt(null);
    setDraftHydratedFor(scopeKey);
  }, [authResolved, userId, editParam, draftHydratedFor, user]);

  /* Keep an on-device draft while writing. */
  useEffect(() => {
    const scopeKey = `${userId ?? 'anon'}:${editParam ?? ''}`;
    if (!authResolved || draftHydratedFor !== scopeKey || loadingEdit) return;
    if (!hasDraftContent(values)) {
      clearDraft(userId);
      setDraftSavedAt(null);
      return;
    }
    const t = window.setTimeout(() => {
      const saved = saveDraft(values, { userId, clientRequestId, editingId });
      if (saved) setDraftSavedAt(saved);
    }, 450);
    return () => window.clearTimeout(t);
  }, [values, userId, clientRequestId, editingId, authResolved, draftHydratedFor, editParam, loadingEdit]);

  useEffect(() => {
    if (receipt) receiptRef.current?.scrollIntoView({ behavior: 'smooth', block: 'start' });
  }, [receipt]);

  useEffect(() => {
    if (serverError) errorRef.current?.scrollIntoView({ block: 'center' });
  }, [serverError]);

  useEffect(() => {
    if (!placeNotice) return;
    if (!atlas.needsChoice) {
      setPlaceNotice(null);
    } else if (!atlas.pending && placeNotice.startsWith('Checking this place')) {
      setPlaceNotice(
        atlas.status === 'error'
          ? 'The Atlas place check could not finish. Retry in “Where it belongs” above, then submit again.'
          : 'Confirm your place or choose the nearest listed city in “Where it belongs” above before submitting.',
      );
    }
  }, [atlas.needsChoice, atlas.pending, atlas.status, placeNotice]);

  const errors: FieldErrors = useMemo(
    () => validateContribution(values),
    [values],
  );

  const update = <K extends keyof ContributionValues>(field: K, value: ContributionValues[K]) =>
    setValues((v) => ({ ...v, [field]: value }));

  const blur = (field: string) => setTouched((t) => ({ ...t, [field]: true }));
  const showError = (field: string) =>
    touched[field] || submitAttempted ? errors[field] : undefined;

  const inputProps = (field: string, describedBy?: string) => ({
    'aria-invalid': Boolean(showError(field)),
    'aria-describedby':
      [describedBy, showError(field) ? `contribution-${field}-error` : undefined]
        .filter(Boolean)
        .join(' ') || undefined,
    onBlur: () => blur(field),
  });

  const discardDraft = () => {
    clearDraft(userId);
    setValues(EMPTY_VALUES);
    setClientRequestId(createClientRequestId());
    setEditingId(undefined);
    setTouched({});
    setSubmitAttempted(false);
    setDraftInfo(null);
    setDraftSavedAt(null);
    setPlaceNotice(null);
    if (editParam) {
      const next = new URLSearchParams(searchParams);
      next.delete('edit');
      setSearchParams(next, { replace: true });
    }
  };

  const onDownloadCopy = () => {
    downloadSubmissionCopy(values);
  };

  const onSubmit = async (event: FormEvent) => {
    event.preventDefault();
    if (submitting || submittingRef.current) return;

    const allTouched: Record<string, boolean> = {};
    Object.keys(EMPTY_VALUES).forEach((k) => (allTouched[k] = true));
    setTouched(allTouched);
    setSubmitAttempted(true);
    setServerError(null);

    if (hasErrors(errors)) {
      const first = Object.keys(errors).find((k) => errors[k]);
      if (first) {
        window.setTimeout(() => document.getElementById(domIdFor(first))?.focus(), 30);
      }
      return;
    }

    if (atlas.needsChoice) {
      setPlaceNotice(
        atlas.pending
          ? 'Checking this place in the Atlas — please wait a moment for it to finish, then click Submit again.'
          : atlas.status === 'error'
            ? 'The Atlas place check could not finish. Retry in “Where it belongs” above, then submit again.'
            : 'Confirm your place or choose the nearest listed city in “Where it belongs” above before submitting.',
      );
      const panel = document.getElementById('contribution-map');
      panel?.focus();
      panel?.scrollIntoView({ block: 'center' });
      return;
    }
    setPlaceNotice(null);
    submittingRef.current = true;
    setSubmitting(true);
    const result = await submitContribution(values, atlas.mapId, {
      clientRequestId,
      replaceId: editingId,
    });
    submittingRef.current = false;
    setSubmitting(false);

    if (!result.ok) {
      // Nothing was saved. Keep the draft and its idempotency key so retries stay safe.
      saveDraft(values, { userId, clientRequestId, editingId });
      setServerError({ message: result.message, signIn: result.code === 'AUTH_REQUIRED' });
      return;
    }

    setLastSubmitted(values);
    setReceipt(result.receipt);
    if (result.receipt.reviewStatus === 'changes_requested') {
      // Keep the draft bound to the saved DB record so resubmitting revises it via PATCH
      // with a fresh idempotency key instead of creating a duplicate row.
      const nextRequestId = createClientRequestId();
      setEditingId(result.receipt.id);
      setClientRequestId(nextRequestId);
      const saved = saveDraft(
        { ...values, declaration: false },
        { userId, clientRequestId: nextRequestId, editingId: result.receipt.id },
      );
      if (saved) setDraftSavedAt(saved);
      setValues((current) => ({ ...current, declaration: false }));
      setTouched({});
      setSubmitAttempted(false);
      if (editParam) {
        setDraftHydratedFor(`${userId ?? 'anon'}:${result.receipt.id}`);
        const next = new URLSearchParams(searchParams);
        next.set('edit', result.receipt.id);
        setSearchParams(next, { replace: true });
      }
      return;
    }

    clearDraft(userId);
    setDraftInfo(null);
    setDraftSavedAt(null);
    setEditingId(undefined);
    setClientRequestId(createClientRequestId());
    setValues(EMPTY_VALUES);
    setTouched({});
    setSubmitAttempted(false);
    if (editParam) {
      const next = new URLSearchParams(searchParams);
      next.delete('edit');
      setSearchParams(next, { replace: true });
    }
    if (result.receipt.reviewStatus === 'published') {
      void refreshFolklore();
    }
  };

  const invalidFields = Object.entries(errors).filter(([, msg]) => Boolean(msg));

  return (
    <div className="contribution">
      <div className="contribution__layout">
        <div className="contribution__main">
          {/* ---- restored draft ---- */}
          {draftInfo && !receipt && (
            <p className="contribution__draft-note" role="status">
              We restored your unfinished draft from this device
              {draftInfo.savedAt
                ? ` (saved ${new Date(draftInfo.savedAt).toLocaleString([], {
                    day: 'numeric',
                    month: 'short',
                    hour: '2-digit',
                    minute: '2-digit',
                  })})`
                : ''}
              .
              <button type="button" className="contribution__draft-discard" onClick={discardDraft}>
                Discard draft
              </button>
            </p>
          )}

          {/* ---- server receipt ---- */}
          {receipt && lastSubmitted && (
            <section
              ref={receiptRef}
              className="contribution__receipt"
              aria-labelledby="contribution-receipt-title"
              role="status"
            >
              <p className="section-label">
                {receipt.reviewStatus === 'published'
                  ? 'Saved and published'
                  : receipt.reviewStatus === 'changes_requested'
                    ? 'Changes needed before publication'
                    : 'Saved for review'}
              </p>
              <h2 id="contribution-receipt-title" className="contribution__receipt-title">
                {receipt.reviewStatus === 'published' ? (
                  <>Thank you — your account is <em>published</em></>
                ) : receipt.reviewStatus === 'changes_requested' ? (
                  <>Your account is saved — <em>revise before publishing</em></>
                ) : (
                  <>Thank you — your account is <em>saved</em></>
                )}
              </h2>
              <p className="contribution__receipt-ref">
                Reference <strong>{receipt.reference}</strong>
                <span aria-hidden="true"> · </span>
                saved{' '}
                {new Date(receipt.receivedAt).toLocaleString([], {
                  day: 'numeric',
                  month: 'long',
                  year: 'numeric',
                  hour: '2-digit',
                  minute: '2-digit',
                })}
              </p>
              <p className="contribution__receipt-stamp">
                {receipt.reviewStatus === 'published' ? 'Published · Unverified'
                  : receipt.reviewStatus === 'changes_requested' ? 'Changes requested · Not yet in Library'
                  : 'Pending review'}
              </p>
              <p className="contribution__receipt-body">
                {receipt.duplicate
                  ? 'This contribution was already saved in the database — no duplicate was created. '
                  : ''}
                “{lastSubmitted.title}” has been saved to the database under the provenance you stated (
                {ACCOUNT_BASES.find((b) => b.id === lastSubmitted.accountBasis)?.label ??
                  'your stated basis'}
                ). {receipt.reason}
              </p>
              <p className="contribution__receipt-actions">
                {receipt.reviewStatus === 'published' && receipt.storyId && (
                  <Link to={`/story/${encodeURIComponent(receipt.storyId)}`} className="btn btn--primary btn--md">
                    Open published entry
                  </Link>
                )}
                <button
                  type="button"
                  className="btn btn--secondary btn--md"
                  onClick={() => downloadSubmissionCopy(lastSubmitted, receipt)}
                >
                  Download your copy
                </button>
                <Link to="/sign-in" className="btn btn--secondary btn--md">
                  My saved contributions
                </Link>
                <Link to="/libraries#lib-shelves" className="btn btn--secondary btn--md">
                  Browse the Library
                </Link>
                {receipt.reviewStatus === 'changes_requested' ? (
                  <>
                    <button
                      type="button"
                      className="btn btn--primary btn--md"
                      onClick={() => {
                        formRef.current?.scrollIntoView({ behavior: 'smooth' });
                        window.setTimeout(() => titleInputRef.current?.focus(), 350);
                      }}
                    >
                      Edit and resubmit
                    </button>
                    <button
                      type="button"
                      className="btn btn--secondary btn--md"
                      onClick={() => {
                        setReceipt(null);
                        discardDraft();
                      }}
                    >
                      Start a new account
                    </button>
                  </>
                ) : (
                  <button
                    type="button"
                    className="btn btn--primary btn--md"
                    onClick={() => {
                      formRef.current?.scrollIntoView({ behavior: 'smooth' });
                      window.setTimeout(() => titleInputRef.current?.focus(), 350);
                    }}
                  >
                    Add another account
                  </button>
                )}
              </p>
            </section>
          )}

          {/* ---- server failure, honestly ---- */}
          {serverError && (
            <div ref={errorRef} className="contribution__server-error" role="alert">
              <p className="contribution__server-error-title">This account was not sent</p>
              <p>{serverError.message}</p>
              <p className="contribution__server-error-actions">
                {serverError.signIn && (
                  <Link to="/sign-in?returnTo=contribute" className="btn btn--primary btn--md">
                    Sign in and return to draft
                  </Link>
                )}
                <button
                  type="button"
                  className="btn btn--secondary btn--md"
                  onClick={onDownloadCopy}
                >
                  Download a copy of this submission
                </button>
                <span>Your draft is preserved on this device so you can retry.</span>
              </p>
            </div>
          )}

          <form ref={formRef} className="contribution__form" onSubmit={onSubmit} noValidate>
            {/* Validation summary, only after a submit attempt. */}
            {submitAttempted && invalidFields.length > 0 && (
              <div className="contribution__summary" role="alert" tabIndex={-1}>
                <p className="contribution__summary-title">
                  A few things need attention — {errorCount(errors)}{' '}
                  {errorCount(errors) === 1 ? 'field is' : 'fields are'} incomplete.
                </p>
                <ul className="contribution__summary-list">
                  {invalidFields.map(([field, message]) => (
                    <li key={field}>
                      <a
                        href={`#${domIdFor(field)}`}
                        onClick={(e) => {
                          e.preventDefault();
                          document.getElementById(domIdFor(field))?.focus();
                          document.getElementById(domIdFor(field))?.scrollIntoView({
                            behavior: 'smooth',
                            block: 'center',
                          });
                        }}
                      >
                        {message}
                      </a>
                    </li>
                  ))}
                </ul>
              </div>
            )}

            {/* ---------- 1 · The story ---------- */}
            <section className="contribution__section" aria-labelledby="contribution-s1">
              <h2 id="contribution-s1" className="contribution__section-title">
                <span className="contribution__index" aria-hidden="true">1</span>
                The story
              </h2>

              <Field
                id="contribution-title"
                label="Story or tradition title"
                error={showError('title')}
                hint="The name it is known by where it belongs, in its own words."
              >
                <input
                  ref={titleInputRef}
                  id="contribution-title"
                  type="text"
                  className="contribution__input"
                  value={values.title}
                  placeholder="e.g. The Night the River Sang"
                  autoComplete="off"
                  {...inputProps('title', 'contribution-title-hint')}
                  onChange={(e) => update('title', e.target.value)}
                />
              </Field>

              <Field
                id="contribution-category"
                label="Cultural category"
                error={showError('category')}
              >
                <select
                  id="contribution-category"
                  className="contribution__input contribution__select"
                  value={values.category}
                  {...inputProps('category')}
                  onChange={(e) =>
                    update('category', e.target.value as ContributionValues['category'])
                  }
                >
                  <option value="">Choose a category…</option>
                  {categories.map((c) => (
                    <option key={c.id} value={c.id}>
                      {c.label}
                    </option>
                  ))}
                </select>
              </Field>
            </section>

            {/* ---------- 2 · Where it belongs ---------- */}
            <section className="contribution__section" aria-labelledby="contribution-s2">
              <h2 id="contribution-s2" className="contribution__section-title">
                <span className="contribution__index" aria-hidden="true">2</span>
                Where it belongs
              </h2>
              <p className="contribution__section-lede">
                Enter a city or district to place your account on the Atlas. You can also name a smaller locality.
              </p>

              <div className="contribution__grid">
                <Field
                  id="contribution-country"
                  label="Country"
                  error={showError('country')}
                  hint="Start typing to find your country."
                >
                  <input
                    id="contribution-country"
                    type="text"
                    className="contribution__input"
                    value={values.country}
                    placeholder="e.g. India"
                    list="contribution-countries"
                    autoComplete="country-name"
                    {...inputProps('country', 'contribution-country-hint')}
                    onChange={(e) => update('country', e.target.value)}
                  />
                  <datalist id="contribution-countries">
                    {(countries ?? countrySuggestions).map((c) => (
                      <option key={c} value={c} />
                    ))}
                  </datalist>
                </Field>

                <Field
                  id="contribution-state"
                  label="State or province"
                  optional
                  error={showError('state')}
                >
                  <input
                    id="contribution-state"
                    type="text"
                    className="contribution__input"
                    value={values.state}
                    placeholder="e.g. Kerala"
                    autoComplete="address-level1"
                    {...inputProps('state')}
                    onChange={(e) => update('state', e.target.value)}
                  />
                </Field>

                <Field
                  id="contribution-district"
                  label="District"
                  optional
                  error={showError('district')}
                >
                  <input
                    id="contribution-district"
                    type="text"
                    className="contribution__input"
                    value={values.district}
                    placeholder="e.g. Thrissur"
                    {...inputProps('district')}
                    onChange={(e) => update('district', e.target.value)}
                  />
                </Field>

                <Field
                  id="contribution-village"
                  label="City, village or locality"
                  optional={Boolean(values.district.trim())}
                  error={showError('village')}
                  hint="Keep the original place name here, even if the pin uses a nearby city."
                >
                  <input
                    id="contribution-village"
                    type="text"
                    className="contribution__input"
                    value={values.village}
                    placeholder="e.g. Cheruthuruthy"
                    {...inputProps('village', 'contribution-village-hint')}
                    onChange={(e) => update('village', e.target.value)}
                  />
                </Field>
              </div>
              {atlas.panel}
            </section>

            {/* ---------- 3 · The account itself ---------- */}
            <section className="contribution__section" aria-labelledby="contribution-s3">
              <h2 id="contribution-s3" className="contribution__section-title">
                <span className="contribution__index" aria-hidden="true">3</span>
                The account itself
              </h2>
              <p className="contribution__section-lede">
                Write it as it was told. Your wording is preserved exactly as submitted —
                translations are kept alongside, never instead.
              </p>

              <Field
                id="contribution-description"
                label="Description of the story"
                error={showError('description')}
                hint={
                  <>
                    {values.description.length.toLocaleString()} / 10,000 characters.
                    A few sentences is plenty to begin.
                  </>
                }
              >
                <textarea
                  id="contribution-description"
                  className="contribution__input contribution__textarea"
                  rows={7}
                  value={values.description}
                  placeholder="Tell it the way it was told to you…"
                  {...inputProps('description', 'contribution-description-hint')}
                  onChange={(e) => update('description', e.target.value)}
                />
              </Field>

              <div className="contribution__grid">
                <Field
                  id="contribution-originalLanguage"
                  label="Original language"
                  error={showError('originalLanguage')}
                  hint="The language the account was originally told in."
                >
                  <input
                    id="contribution-originalLanguage"
                    type="text"
                    className="contribution__input"
                    value={values.originalLanguage}
                    placeholder="e.g. Quechua, Malayalam, Yoruba"
                    list="contribution-languages"
                    {...inputProps('originalLanguage', 'contribution-originalLanguage-hint')}
                    onChange={(e) => update('originalLanguage', e.target.value)}
                  />
                  <datalist id="contribution-languages">
                    {languageSuggestions.map((l) => (
                      <option key={l} value={l} />
                    ))}
                  </datalist>
                </Field>

                <Field
                  id="contribution-source"
                  label="Source of the account"
                  error={showError('source')}
                  hint="Who told it, where you heard or read it, and when."
                >
                  <input
                    id="contribution-source"
                    type="text"
                    className="contribution__input"
                    value={values.source}
                    placeholder="e.g. Told by my grandmother in Kochi, 2024"
                    {...inputProps('source', 'contribution-source-hint')}
                    onChange={(e) => update('source', e.target.value)}
                  />
                </Field>
              </div>

              <Field
                id="contribution-translatedVersion"
                label="Translated version"
                optional
                error={showError('translatedVersion')}
                hint="A translation, if you have one. Leave blank if the description is already in the language you want read."
              >
                <textarea
                  id="contribution-translatedVersion"
                  className="contribution__input contribution__textarea contribution__textarea--short"
                  rows={4}
                  value={values.translatedVersion}
                  placeholder="Translation of the account above…"
                  {...inputProps('translatedVersion', 'contribution-translatedVersion-hint')}
                  onChange={(e) => update('translatedVersion', e.target.value)}
                />
              </Field>
            </section>

            {/* ---------- 4 · How you know it ---------- */}
            <section className="contribution__section" aria-labelledby="contribution-s4">
              <h2 id="contribution-s4" className="contribution__section-title">
                <span className="contribution__index" aria-hidden="true">4</span>
                How you know it
              </h2>
              <p className="contribution__section-lede">
                This is your statement, kept with the account. It is not checked or
                endorsed by ROOTS at submission — it travels with the story so a
                reviewer can read it in context.
              </p>

              <fieldset
                className="choice-group"
                onBlur={() => blur('accountBasis')}
                aria-invalid={Boolean(showError('accountBasis'))}
              >
                <legend className="contribution__label">How do you know this story?</legend>
                <div className="choice-group__grid choice-group__grid--basis">
                  {ACCOUNT_BASES.map((basis) => (
                    <label key={basis.id} className="choice-card">
                      <input
                        type="radio"
                        name="account-basis"
                        value={basis.id}
                        checked={values.accountBasis === basis.id}
                        onChange={() => update('accountBasis', basis.id as AccountBasis)}
                      />
                      <span className="choice-card__title">{basis.label}</span>
                      <span className="choice-card__blurb">{basis.blurb}</span>
                    </label>
                  ))}
                </div>
                {showError('accountBasis') && (
                  <p className="contribution__error" id="contribution-accountBasis-error" role="alert">
                    {showError('accountBasis')}
                  </p>
                )}
              </fieldset>

              <fieldset
                className="choice-group"
                onBlur={() => blur('contributorType')}
                aria-invalid={Boolean(showError('contributorType'))}
              >
                <legend className="contribution__label">I am contributing as a…</legend>
                <div className="choice-group__grid choice-group__grid--types">
                  {CONTRIBUTOR_TYPES.map((type) => (
                    <label key={type.id} className="choice-card choice-card--pill">
                      <input
                        type="radio"
                        name="contributor-type"
                        value={type.id}
                        checked={values.contributorType === type.id}
                        onChange={() => update('contributorType', type.id as ContributorType)}
                      />
                      <span className="choice-card__title">{type.label}</span>
                      <span className="choice-card__blurb">{type.blurb}</span>
                    </label>
                  ))}
                </div>
                {showError('contributorType') && (
                  <p className="contribution__error" id="contribution-contributorType-error" role="alert">
                    {showError('contributorType')}
                  </p>
                )}
              </fieldset>

              {values.contributorType === 'other' && (
                <Field
                  id="contribution-contributorTypeOther"
                  label="Other — in your own words"
                  error={showError('contributorTypeOther')}
                >
                  <input
                    id="contribution-contributorTypeOther"
                    type="text"
                    className="contribution__input"
                    value={values.contributorTypeOther}
                    placeholder="e.g. Schoolteacher collecting for our village library"
                    {...inputProps('contributorTypeOther')}
                    onChange={(e) => update('contributorTypeOther', e.target.value)}
                  />
                </Field>
              )}
            </section>

            {/* ---------- 5 · Credit ---------- */}
            <section className="contribution__section" aria-labelledby="contribution-s5">
              <h2 id="contribution-s5" className="contribution__section-title">
                <span className="contribution__index" aria-hidden="true">5</span>
                Credit and attribution
              </h2>
              <p className="contribution__section-lede">
                Your attribution is preserved with the submission and honoured everywhere
                the account is shown — exactly as it is for the folklore already in the
                archive.
              </p>

              <fieldset
                className="choice-group"
                onBlur={() => blur('attribution')}
                aria-invalid={Boolean(showError('attribution'))}
              >
                <legend className="contribution__label">May you be named?</legend>
                <div className="choice-group__grid choice-group__grid--basis">
                  <label className="choice-card">
                    <input
                      type="radio"
                      name="attribution"
                      value="permitted"
                      checked={values.attribution === 'permitted'}
                      onChange={() => update('attribution', 'permitted')}
                    />
                    <span className="choice-card__title">Name me as contributor</span>
                    <span className="choice-card__blurb">
                      Credit me by the name below, wherever this account appears.
                    </span>
                  </label>
                  <label className="choice-card">
                    <input
                      type="radio"
                      name="attribution"
                      value="withheld"
                      checked={values.attribution === 'withheld'}
                      onChange={() => update('attribution', 'withheld')}
                    />
                    <span className="choice-card__title">Keep my name private</span>
                    <span className="choice-card__blurb">
                      My name is kept only with the submission for reviewers — it is never
                      published.
                    </span>
                  </label>
                </div>
                {showError('attribution') && (
                  <p className="contribution__error" id="contribution-attribution-error" role="alert">
                    {showError('attribution')}
                  </p>
                )}
              </fieldset>

              <div className="contribution__grid">
                <Field
                  id="contribution-contributorName"
                  label={
                    values.attribution === 'withheld'
                      ? 'Your name (kept privately) '
                      : 'Credit name'
                  }
                  optional={values.attribution === 'withheld'}
                  error={showError('contributorName')}
                  hint={
                    values.attribution === 'withheld'
                      ? 'Optional, and never published while attribution is withheld.'
                      : 'How you would like to be credited, if naming is permitted.'
                  }
                >
                  <input
                    id="contribution-contributorName"
                    type="text"
                    className="contribution__input"
                    value={values.contributorName}
                    placeholder="e.g. Rosa Quispe"
                    autoComplete="name"
                    {...inputProps(
                      'contributorName',
                      'contribution-contributorName-hint',
                    )}
                    onChange={(e) => update('contributorName', e.target.value)}
                  />
                </Field>

                <Field
                  id="contribution-institutionName"
                  label="Institution or community"
                  optional
                  error={showError('institutionName')}
                  hint="A choir, guild, archive or collective the account belongs to, if any."
                >
                  <input
                    id="contribution-institutionName"
                    type="text"
                    className="contribution__input"
                    value={values.institutionName}
                    placeholder="e.g. Birbhum Baul Collective"
                    {...inputProps('institutionName', 'contribution-institutionName-hint')}
                    onChange={(e) => update('institutionName', e.target.value)}
                  />
                </Field>
              </div>

              <Field
                id="contribution-contactEmail"
                label="Contact email"
                optional
                error={showError('contactEmail')}
                hint="Only so a reviewer can ask about this account. Never published with the story."
              >
                <input
                  id="contribution-contactEmail"
                  type="email"
                  className="contribution__input"
                  value={values.contactEmail}
                  placeholder="you@example.org"
                  autoComplete="email"
                  {...inputProps('contactEmail', 'contribution-contactEmail-hint')}
                  onChange={(e) => update('contactEmail', e.target.value)}
                />
              </Field>
            </section>

            {/* ---------- 6 · Declaration + submit ---------- */}
            <section className="contribution__section contribution__declare" aria-labelledby="contribution-s6">
              <h2 id="contribution-s6" className="contribution__section-title">
                <span className="contribution__index" aria-hidden="true">6</span>
                Declaration
              </h2>

              <div className="contribution__field">
                <label className="contribution__check">
                  <input
                    type="checkbox"
                    id="contribution-declaration"
                    checked={values.declaration}
                    aria-invalid={Boolean(showError('declaration'))}
                    aria-describedby={
                      showError('declaration') ? 'contribution-declaration-error' : undefined
                    }
                    onBlur={() => blur('declaration')}
                    onChange={(e) => update('declaration', e.target.checked)}
                  />
                  <span className="contribution__check-text">
                    I confirm this account is shared in good faith, that I have the right to
                    share it, and I understand ROOTS will store it as received and consider it
                    for <strong>automatic publication</strong>, and will not publish it under
                    a name I have asked to keep private.
                  </span>
                </label>
                {showError('declaration') && (
                  <p className="contribution__error" id="contribution-declaration-error" role="alert">
                    {showError('declaration')}
                  </p>
                )}
              </div>

              {placeNotice && (
                <p className="contribution__draft-note" role="status" aria-live="polite">
                  {placeNotice}
                </p>
              )}

              <div className="contribution__submit-row">
                <button
                  type="submit"
                  className="btn btn--primary btn--md"
                  disabled={submitting || loadingEdit}
                  aria-busy={submitting || loadingEdit}
                >
                  {submitting
                    ? 'Sending…'
                    : loadingEdit
                      ? 'Loading…'
                      : editingId
                        ? 'Resubmit changes'
                        : 'Submit this account'}
                </button>
                <button
                  type="button"
                  className="btn btn--secondary btn--md"
                  onClick={onDownloadCopy}
                >
                  Download a copy of this submission
                </button>
              </div>

              <p className="contribution__draft-status" role="status" aria-live="polite">
                {draftSavedAt
                  ? `Draft saved on this device at ${new Date(draftSavedAt).toLocaleTimeString(
                      [],
                      { hour: '2-digit', minute: '2-digit' },
                    )}. It is not a submission until you send it below.`
                  : 'While you write, a draft is kept on this device. It is not a submission until you send it.'}
              </p>
              <p className="contribution__submit-note">
                Include whatever source detail you have — optional links are welcome, never required.
              </p>
            </section>
          </form>
        </div>

        <SubmissionPreview values={values} />
      </div>
    </div>
  );
}
