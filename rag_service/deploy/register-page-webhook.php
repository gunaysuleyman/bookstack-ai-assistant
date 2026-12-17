<?php

require '/app/www/vendor/autoload.php';
$app = require '/app/www/bootstrap/app.php';
$app->make(\Illuminate\Contracts\Console\Kernel::class)->bootstrap();

$base = 'http://rag_service:8000';
$secret = trim(stream_get_contents(STDIN));
if ($secret === '') {
    throw new RuntimeException('Missing the webhook token on standard input');
}
$context = stream_context_create(['http' => ['timeout' => 3, 'follow_location' => 0]]);
$body = @file_get_contents($base . '/ready', false, $context);
$ready = is_string($body) ? json_decode($body, true) : [];
$policy = $ready['egress_policy'] ?? [];
$policyMode = ($policy['mode'] ?? '') === 'policy';
$guarded = $policyMode
    ? (($policy['restricted_indexed_pages'] ?? -1) === 0)
    : (!empty($ready['revision_approval_required']) && !empty($ready['approved_active_pages']));
if (empty($ready['ready']) || !$guarded || empty($ready['adaptive_indexing']) || empty($ready['worker'])) {
    throw new RuntimeException('The RAG worker must be ready with adaptive indexing and the egress policy or an approved active revision');
}

$endpoint = $base . '/api/webhook?token=' . rawurlencode($secret);
$validator = new \BookStack\Util\SsrUrlValidator();
if (!$validator->allowed($endpoint)) {
    throw new RuntimeException('BookStack must allow http://rag_service:8000/api/webhook in its SSR settings');
}

$events = ['page_create', 'page_update', 'page_delete', 'book_update'];
if ($policyMode) {
    // Moves and container changes can put a page into or out of a denied book or chapter.
    $events = array_merge($events, [
        'page_move', 'page_restore', 'book_delete', 'book_sort',
        'chapter_create', 'chapter_update', 'chapter_move', 'chapter_delete', 'bookshelf_update',
    ]);
}
$name = 'RAG page updates';
\Illuminate\Support\Facades\DB::transaction(function () use ($name, $endpoint, $events): void {
    $hook = \BookStack\Activity\Models\Webhook::query()->firstOrNew(['name' => $name]);
    $hook->forceFill(['active' => true, 'endpoint' => $endpoint, 'timeout' => 10])->save();
    $hook->updateTrackedEvents($events);
});
echo json_encode(['configured' => true, 'events' => $events], JSON_THROW_ON_ERROR) . PHP_EOL;
