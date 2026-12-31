"""Retain source CAD metadata from constant-attribute binary STL byte for byte.

No color inference or synthetic material. A nonuniform attribute table needs
a per-face correspondence; it cannot be propagated by this geometry profile.
"""
import hashlib,struct
from pathlib import Path
import numpy as np
from ..game import intake
from ..regrid.source import need

def decode(raw,ext):
    if ext!='.stl':
        return (*intake.unpack(raw,ext),None)
    need(len(raw)>=84,'truncated STL header')
    count=struct.unpack_from('<I',raw,80)[0]
    need(count and len(raw)==84+count*50,'invalid binary STL byte count')
    header=raw[:80]
    need(b'COLOR=' not in header.upper() and b'MATERIAL=' not in header.upper(),
         'explicit STL colour or material requires a mapped attribute channel')
    records=np.frombuffer(raw,dtype='<3f4,(3,3)<f4,<u2',offset=84)
    words=records['f2']
    need((words==words[0]).all(),'non-uniform STL facet attributes require source-face correspondence')
    metadata=dict(encoding='binary STL opaque constant uint16 LE',header_hex=header.hex(),
                  word=int(words[0]),count=count,stream_sha256=hashlib.sha256(words.tobytes()).hexdigest())
    xyz=records['f1'].reshape(-1,3)
    v,ids=np.unique(xyz,axis=0,return_inverse=True)
    return v.astype(float),ids.reshape(-1,3),metadata

def verify(raw,info):
    need(len(raw)>=84 and len(raw)==84+50*info['count'],'STL count changed')
    recorded=raw[132::50]
    word=struct.pack('<H',info['word'])
    need(raw[:80].hex()==info['header_hex'] and recorded==word[:1]*info['count'] and
         raw[133::50]==word[1:]*info['count'] and
         hashlib.sha256(word*info['count']).hexdigest()==info['stream_sha256'],
         'source STL attribute bytes changed')

def read(path,unit,*,expected,stitch=False):
    need(unit in ('mm','m'),'explicit unit mm or m required')
    path=Path(path)
    raw=path.read_bytes()
    sha=hashlib.sha256(raw).hexdigest()
    need(sha==expected.lower(),'source bytes changed')
    v,f,metadata=decode(raw,path.suffix.lower())
    if metadata:verify(raw,metadata)
    v,f,r=intake.prepare(v*(1000. if unit=='m' else 1.),f,stitch=stitch)
    r.update(sha256=sha,unit=unit,stitch=stitch,stl_attributes=metadata)
    return v,f,r
