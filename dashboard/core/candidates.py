from typing import cast

from dashboard.core import models
from pfas.core import candidates as catalog
from pfas.core import workspace


def load() -> list[models.CandidateRecord]:
    return cast(
        list[models.CandidateRecord],
        catalog.dashboard_candidates(workspace=workspace.read_workspace()),
    )


TFA: models.CandidateRecord = {
    "id": catalog.REFERENCE_ID,
    "cid": catalog.REFERENCE_CID,
    "smiles": catalog.REFERENCE_SMILES,
    "fields": catalog.REFERENCE_FIELDS,
}
