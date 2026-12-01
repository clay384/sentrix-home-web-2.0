"""Execute the product's source-asset search, including person-only and appearance lookup."""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from dataclasses import replace

from sentrix.application.gallery_contract import (
    GalleryAsset,
    GalleryHit,
    GalleryOccurrence,
    GallerySearchRequest,
    GallerySearchResult,
    InvalidGalleryQuery,
    UnknownGalleryMediaType,
)
from sentrix.application.retrieval.evaluate_conditions import EvaluateConditions
from sentrix.application.retrieval.retrieve_evidence import EvidenceRequest, EvidenceResult, RetrieveEvidence
from sentrix.domain.identity.models import PersonOccurrenceRecord
from sentrix.domain.identity.ports import FaceRepository
from sentrix.domain.media.capture_time import within_time_bounds
from sentrix.domain.media.models import Asset, MediaType
from sentrix.domain.media.ports import AssetRepository
from sentrix.domain.retrieval.conditions import Condition
from sentrix.domain.retrieval.time_expression import compile_time_expression

log = logging.getLogger(__name__)


def _with_occurrences(hit: GalleryHit, records: Sequence[PersonOccurrenceRecord], rank: int) -> GalleryHit:
    fields = set(hit.matched_fields)
    refs = set(hit.evidence_refs)
    channels = dict(hit.channels)
    channels.setdefault("person_occurrence", rank)
    occurrences = []
    for row in records:
        fields.update(row.matched_fields)
        refs.update(row.evidence_refs)
        occurrences.append(
            GalleryOccurrence(
                face_instance_id=row.face_instance_id,
                asset_id=row.asset_id,
                observation_id=row.observation_id,
                person_id=row.person_id,
                display_label=row.display_label,
                identity_state=row.identity_state,
                bbox=row.bbox,
                description=row.description,
                matched_fields=row.matched_fields,
                evidence_refs=row.evidence_refs,
                source_revision=row.description_revision,
            )
        )
    return replace(
        hit,
        channels=channels,
        matched_fields=tuple(sorted(fields)),
        matched_occurrences=tuple(occurrences),
        evidence_refs=tuple(sorted(refs)),
        source_revision=max(hit.source_revision, *(row.description_revision for row in records)),
    )


class NativeGallerySearch:
    def __init__(
        self,
        *,
        retrieve: RetrieveEvidence,
        assets: AssetRepository,
        faces: FaceRepository,
        resolve_names: Callable[[Sequence[str], str], tuple[str, ...] | None],
        conditions: EvaluateConditions,
    ) -> None:
        self._retrieve = retrieve
        self._assets = assets
        self._faces = faces
        self._resolve_names = resolve_names
        self._conditions = conditions

    def _linked_assets(self, request: GallerySearchRequest) -> tuple[str, ...] | None:
        scope = request.scope_id or ""
        linked = self._resolve_names(request.person_names, scope)
        for pid in dict.fromkeys(p.strip() for p in request.person_ids if p.strip()):
            matching = self._faces.asset_ids_for_person(pid, scope_id=scope)
            if linked is None:
                linked = matching
            else:
                eligible = set(matching)
                linked = tuple(aid for aid in linked if aid in eligible)
        return linked

    def _occurrences(
        self,
        request: GallerySearchRequest,
        allowed: set[str] | None,
    ) -> dict[str, list[PersonOccurrenceRecord]]:
        if not request.description.strip():
            return {}
        expected = {pid.strip() for pid in request.person_ids if pid.strip()}
        by_asset: dict[str, list[PersonOccurrenceRecord]] = {}
        for row in self._faces.list_occurrences(
            scope_id=request.scope_id or "",
            description_query=request.description,
            limit=max(request.limit * 4, 50),
        ):
            if expected and row.person_id not in expected:
                continue
            if allowed is None or row.asset_id in allowed:
                by_asset.setdefault(row.asset_id, []).append(row)
        return by_asset

    def _originals(self, ids: Sequence[str], scope: str | None) -> dict[str, Asset]:
        unique = list(dict.fromkeys(ids))
        originals = {}
        for offset in range(0, len(unique), 500):
            batch = unique[offset : offset + 500]
            rows = self._assets.get_many(batch)
            for aid in batch:
                asset = rows.get(aid)
                if asset is None:
                    log.warning("检索命中了一个已不存在的资产，已丢弃: %s", aid)
                elif not (asset.parent_asset_id or asset.derived_kind or (scope and asset.scope_id != scope)):
                    originals[aid] = asset
        return originals

    def search_assets(self, request: GallerySearchRequest) -> GallerySearchResult:
        try:
            media = (MediaType(request.media_type),) if request.media_type.strip() else ()
        except ValueError as error:
            raise UnknownGalleryMediaType(f"未知的媒体类型: {request.media_type}") from error
        phrase, description = request.query.strip(), request.description.strip()
        place, time_range = request.place.strip(), request.time_range.strip()
        if not any((phrase, description, request.person_names, request.person_ids, place, time_range, media)):
            raise InvalidGalleryQuery("至少需要一个检索条件")
        if not 1 <= request.limit <= 100:
            raise InvalidGalleryQuery("limit 需在 1-100 之间")
        linked = self._linked_assets(request)
        bounds = None
        filters = []
        if time_range:
            compiled = compile_time_expression(time_range, as_of=request.as_of, timezone=request.timezone)
            if not compiled.ok:
                raise InvalidGalleryQuery(f"时间条件无效（{compiled.invalid_reason}），检索没有执行")
            bounds = compiled.bounds
            filters.append(Condition(dimension="time", value=time_range, key="time", bounds=bounds))
        place_filter = (Condition(dimension="place", value=place, key="place"),) if place else ()
        filters.extend(place_filter)
        if media:
            filters.append(Condition(dimension="media", value=media[0].value, key="media"))

        occurrences = self._occurrences(request, set(linked) if linked is not None else None)
        result = EvidenceResult()
        if phrase:
            result = self._retrieve.execute(
                EvidenceRequest(
                    text=request.query,
                    scope_id=request.scope_id or None,
                    limit=request.limit,
                    time_bounds=bounds,
                    media_types=media,
                    place=place,
                    linked_person_assets=linked,
                    conditions=tuple(filters),
                )
            )
        # Appearance and person-only listing are independent sources. Apply the same place
        # evaluator that filters free-text candidates; no face score can override a hard filter.
        additional = tuple(occurrences)
        if not phrase and not description:
            additional = linked or ()
        blocked: set[str] = set()
        if additional and place_filter:
            judged = self._conditions.filter(additional, place_filter, scope_id=request.scope_id or None)
            blocked = set(additional) - set(judged.kept)
        candidate_ids = [candidate.asset_id for candidate in result.hits]
        candidate_ids.extend(aid for aid in additional if aid not in blocked)
        originals = self._originals(candidate_ids, request.scope_id)
        hits: dict[str, GalleryHit] = {}
        for candidate in result.hits:
            asset = originals.get(candidate.asset_id)
            if asset:
                hits[asset.id] = GalleryHit(
                    asset=GalleryAsset.from_asset(asset),
                    score=candidate.score,
                    channels=dict(candidate.channels),
                    raw_scores=dict(candidate.raw_scores),
                )

        for rank, asset_id in enumerate(additional, 1):
            if asset_id in blocked:
                continue
            hit = hits.get(asset_id)
            if hit is None:
                asset = originals.get(asset_id)
                if not asset or (media and asset.media_type not in media):
                    continue
                if bounds is not None and within_time_bounds(bounds, asset.captured_at) is False:
                    continue
                if description:
                    score = max(row.match_score for row in occurrences[asset_id])
                    hit = GalleryHit(
                        GalleryAsset.from_asset(asset), score, raw_scores={"person_occurrence": score}
                    )
                else:
                    hit = GalleryHit(GalleryAsset.from_asset(asset), 0.0, channels={"person": rank})
            hits[asset_id] = _with_occurrences(hit, occurrences[asset_id], rank) if description else hit

        return GallerySearchResult(
            query=request.query,
            items=tuple(hits.values())[: request.limit],
            backend=result.backend,
            degraded=result.degraded,
            degraded_reason=result.degraded_reason,
            authoritative_vectors=result.authoritative_vectors,
            excluded_count=result.excluded_count,
            channel_trace=tuple(result.channel_trace),
        )
