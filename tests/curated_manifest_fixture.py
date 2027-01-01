"""Test-owned explicit synthetic operator review; no production receipt."""
import os
import tempfile
from pathlib import Path
from unittest.mock import patch

import curated_evidence as ce
import curated_manifest as manifest


def reset_manifest(test):
    flags=patch.dict(os.environ,{manifest.PATH_ENV:'',manifest.PIN_ENV:''})
    flags.start();test.addCleanup(flags.stop)
    directory=tempfile.TemporaryDirectory(prefix='raphael-synthetic-manifest-')
    test.addCleanup(directory.cleanup)
    test.manifest_dir=Path(directory.name)
    test.manifest_number=0


def review_manifest(test):
    test.manifest_number+=1
    path=test.manifest_dir/f'reviewed-{test.manifest_number}.json'
    candidate=ce.manifest_candidate()
    pin=ce.approve_manifest(candidate,manifest.digest(candidate),reviewer='Synthetic test operator',
                           attested=True,output=path)
    os.environ[manifest.PATH_ENV]=str(path)
    os.environ[manifest.PIN_ENV]=pin
    return candidate,pin,path
