import { randomUUID } from 'node:crypto';
import { expect, test } from '@playwright/test';

async function register(page) {
  await page.getByRole('button', { name: 'Create an account' }).click();
  await page.getByLabel('Full name').fill('Test participant');
  await page.getByLabel('Email address').fill('screening+' + randomUUID() + '@example.com');
  await page.getByLabel('Password').fill('Sample-test-password-4829');
  await page.getByRole('button', { name: 'Create account', exact: true }).click();
  await expect(page.getByRole('button', { name: 'Sign out' })).toBeVisible();
}

test('dashboard motion follows the live reduced-motion preference', async ({ page }) => {
  await page.emulateMedia({ reducedMotion: 'no-preference' });
  await page.goto('/');
  const film = page.locator('.home-film');
  const sweep = () => film.evaluate(el => getComputedStyle(el, '::after').animationName);
  await expect.poll(sweep).toBe('film-sweep');
  await page.emulateMedia({ reducedMotion: 'reduce' });
  await expect.poll(sweep).toBe('none');
  await page.getByRole('link', { name: 'Start screening' }).click();
  const answer = page.locator('input[name="q1_hyper"][value="1"]');
  await answer.check();
  await expect(answer).toBeChecked();
});

test('missing questions and blank answers keep the assessment closed to submission', async ({ page }) => {
  await page.route('**/api/ml/questions', (route) =>
    route.fulfill({ json: { questions: [], feature_keys: [] } })
  );
  await page.goto('/#assessment');
  await expect(page.getByRole('alert')).toContainText('could not be loaded');
  await expect(page.getByRole('button', { name: 'Continue' })).toHaveCount(0);
  await page.unroute('**/api/ml/questions');
  await page.getByRole('button', { name: 'Retry questionnaire' }).click();
  await page.getByRole('button', { name: 'Continue' }).click();
  await expect(page.getByRole('heading', { name: 'Mood & sleep' })).toBeVisible();
  await expect(page.locator('input:checked')).toHaveCount(0);
  await expect(page.locator('input[name="q1_hyper"]').first()).toBeFocused();
});

test('guest can save after registration, retry a lost response, and keep accounts separate', async ({
  page,
  context,
}) => {
  test.setTimeout(150000);
  const errors = [];
  page.on('pageerror', (error) => errors.push(error.message));
  await page.goto('/#assessment');
  const first = page.locator('input[name="q1_hyper"][value="1"]');
  await first.focus();
  await first.press('Space');
  await page.getByRole('link', { name: 'History', exact: true }).click();
  await page.goBack();
  await expect(first).toBeChecked();

  for (const count of [7, 6, 3]) {
    const questions = page.locator('fieldset.question-row');
    await expect(questions).toHaveCount(count);
    for (const question of await questions.all()) {
      if (!(await question.locator('input:checked').count()))
        await question.getByRole('radio').first().check();
    }
    await page.getByRole('button', { name: 'Continue' }).click();
  }
  await page.getByLabel('Screening model').selectOption('decision_tree');
  await page.getByLabel('Journal reflection').fill('Synthetic test reflection for a saved screening.');
  await page.getByRole('button', { name: 'View screening result' }).click();
  await expect(page.getByRole('heading', { name: 'Your screening result' })).toBeVisible({ timeout: 60000 });
  await page.getByRole('button', { name: 'Sign in to save' }).click();
  await register(page);
  await expect(page.getByRole('heading', { name: 'Your screening result' })).toBeVisible();

  // Lose the acknowledgement after the server has received the first save.
  await page.route(
    '**/api/assessments/',
    async (route) => {
      const response = await route.fetch();
      expect(response.ok()).toBeTruthy();
      await route.abort('failed');
    },
    { times: 1 }
  );
  await page.getByRole('button', { name: 'Save to history' }).click();
  await expect(page.getByRole('alert')).toBeVisible();
  await page.getByRole('button', { name: 'Save to history' }).click();
  await expect(page.getByRole('button', { name: 'Saved to history' })).toBeDisabled();
  await page.getByRole('link', { name: 'Explore explanation' }).click();
  await page.getByRole('radio', { name: 'LIME' }).check();
  await expect(page.getByRole('heading', { name: 'Local decision rules' })).toBeVisible();
  await page.getByRole('link', { name: 'Back to result' }).click();
  await expect(page.getByRole('button', { name: 'Saved to history' })).toBeDisabled();
  await page.getByRole('link', { name: 'View history' }).click();
  await expect(page.getByRole('row')).toHaveCount(2);
  const detail = page.getByRole('button', { name: /Details for screening/ });
  await detail.focus();
  await detail.press('Enter');
  await expect(page.getByText('Synthetic test reflection for a saved screening.')).toBeVisible();

  const other = await context.newPage();
  await other.goto('/#history');
  await other.getByRole('button', { name: 'Sign out' }).click();
  await expect(page.getByRole('heading', { name: 'Sign in to view your screenings.' })).toBeVisible();
  await other.getByRole('link', { name: 'Sign in', exact: true }).click();
  await register(other);
  await other.getByRole('link', { name: 'History', exact: true }).click();
  await expect(other.getByRole('heading', { name: 'No saved screenings yet.' })).toBeVisible();
  await expect(page.getByText('Synthetic test reflection for a saved screening.')).toHaveCount(0);
  expect(errors).toEqual([]);
});

test('a temporary account outage preserves questionnaire answers during recovery', async ({ page }) => {
  await page.goto('/#auth');
  await register(page);
  await page.route('**/api/auth/me', (route) =>
    route.fulfill({ status: 503, json: { detail: 'Temporarily offline' } })
  );
  await page.goto('/#assessment');
  await page.reload();
  await expect(page.getByRole('alert')).toContainText('could not be checked');
  const answer = page.locator('input[name="q1_hyper"][value="1"]');
  await answer.check();
  await page.unroute('**/api/auth/me');
  await page.getByRole('button', { name: 'Retry session' }).click();
  await expect(page.getByRole('button', { name: 'Sign out' })).toBeVisible();
  await expect(answer).toBeChecked();
  await expect(page.getByRole('alert')).toHaveCount(0);
});
