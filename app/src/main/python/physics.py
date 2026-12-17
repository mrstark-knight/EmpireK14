# SPDX-License-Identifier: GPL-3.0-or-later
"""Lossless 2580 blocks, dependency selection and reference-aware merging.

No model names, source offsets, vertex counts or paths are built into this module.
Opaque solver payloads are preserved. Unknown reference-bearing layouts fail closed.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
import copy
import hashlib
import math
import struct


class PhysicsError(ValueError):
    pass


def require(ok, message):
    if not ok:
        raise PhysicsError(message)


def uint(buf, off):
    require(0 <= off <= len(buf)-4, 'Integer outside block bounds.')
    return struct.unpack_from('<I',buf,off)[0]


def setuint(buf,off,value):
    require(0 <= value <= 0xffffffff, 'Index exceeds the 32-bit format limit.')
    struct.pack_into('<I',buf,off,value)


CONTAINERS={0,1,2,5,6,9,19,23,25,27,31,32}
KNOWN_KINDS=CONTAINERS|{3,4,7,8,10,11,12,13,14,15,16,17,18,20,21,22,24,26,28,29,33,36,37}


@dataclass
class Block:
    head: bytearray
    body: bytearray=field(default_factory=bytearray)
    children: list['Block']=field(default_factory=list)
    original_offset: int=0

    @property
    def kind(self):return uint(self.head,0)
    @property
    def count(self):return uint(self.head,12)
    def get(self,offset):return uint(self.head,offset)
    def set(self,offset,value):setuint(self.head,offset,value)
    def walk(self,kind=None):
        if kind is None or self.kind==kind:yield self
        for child in self.children:yield from child.walk(kind)
    def build(self):
        payload=b''.join(c.build() for c in self.children) if self.kind in CONTAINERS else bytes(self.body)
        h=bytearray(self.head)
        setuint(h,8,len(h)+len(payload))
        if self.kind in CONTAINERS:setuint(h,12,len(self.children))
        return bytes(h)+payload


def read_blocks(data):
    def read(at,end,depth=0):
        require(depth<32 and at+16<=end, f'Truncated/deep block at 0x{at:X}.')
        kind,header,size,count=struct.unpack_from('<4I',data,at)
        require(16<=header<=size and header%4==0 and at+size<=end,
                f'Invalid block bounds at 0x{at:X}.')
        b=Block(bytearray(data[at:at+header]),original_offset=at)
        if kind in CONTAINERS:
            pos=at+header
            while pos<at+size:
                child,pos=read(pos,at+size,depth+1);b.children.append(child)
            require(count==len(b.children),f'Container {kind} at 0x{at:X} has an incorrect child count.')
        else:b.body=bytearray(data[at+header:at+size])
        return b,at+size
    root,end=read(0,len(data))
    require(root.kind==0 and len(root.head)==32,'Expected a raw 2580 root with a 32-byte header, not a PAC container.')
    trailer=data[end:]
    require(not any(trailer),'Nonzero bytes after the root: extract the raw 2580 entry first.')
    require(len(trailer)<4096,'Unexpectedly large trailing padding.')
    return root,bytes(trailer)


def table(root,kind,optional=False):
    found=[c for c in root.children if c.kind==kind]
    require(len(found)<=1 and (found or optional),f'Expected one kind-{kind} table/collection.')
    return found[0] if found else None


def name_text(b):
    require(b.kind==24 and b'\0' in b.body,'Invalid name leaf.')
    try:return bytes(b.body).split(b'\0',1)[0].decode('ascii')
    except UnicodeError as exc:raise PhysicsError('Non-ASCII name not supported.') from exc


def rename_leaf(b,name):
    raw=name.encode('ascii')+b'\0'
    b.body=bytearray(raw+b'\0'*((-len(raw))%4))


def names(root,kind):
    t=table(root,kind)
    require(t.get(16)==len(t.children),f'Kind-{kind} name count mismatch.')
    return [name_text(c) for c in t.children]


def binding(b):
    require(len(b.head)==160,'Unsupported kind-17 binding header; cannot safely find its proxy name.')
    raw=bytes(b.head[12:140])
    require(b'\0' in raw,'Unterminated proxy binding name.')
    try:return raw.split(b'\0',1)[0].decode('ascii')
    except UnicodeError as exc:raise PhysicsError('Non-ASCII binding name.') from exc


def skin_layout(b):
    require(b.kind==21 and len(b.head)==32,'Unsupported skin block header.')
    n,wc,palette_n=b.get(16),b.get(20),b.count
    require(0<n<10000000 and 0<wc<=32 and 0<palette_n<=65536,'Unsupported skin counts.')
    require(len(b.body)==n*32+palette_n*4+n*wc*8,'Skin payload length disagrees with particle/palette/influence counts.')
    palette=list(struct.unpack_from('<%dI'%palette_n,b.body,n*32))
    return n,wc,palette,n*32+palette_n*4


def refs(root):
    """Typed references only. Local vertex/constraint integers are never rebased."""
    for b in root.walk():
        k=b.kind
        if k in (5,27,8):yield 'object',b.head,16
        elif k==6:
            yield 'object',b.head,16;yield 'object',b.head,20
        elif k in (3,4):
            yield 'object',b.head,12;yield 'bone',b.head,16
        elif k==21:
            n,wc,pal,start=skin_layout(b)
            for i in range(len(pal)):yield 'bone',b.body,n*32+i*4
        elif k==29:
            require(len(b.body)==b.count*20,'Driven-bone row count mismatch.')
            for at in range(0,len(b.body),20):yield 'bone',b.body,at


def relocate(root,om,bm):
    for ns,buf,at in refs(root):
        mapping=om if ns=='object' else bm;old=uint(buf,at)
        require(old in mapping,f'No {ns} mapping for index {old}.')
        setuint(buf,at,mapping[old])


def canonical(data,cookie):
    # Comparison ONLY; never used to write/rewrite live physics values.
    # The cookie repeats in both header formats and name-leaf count fields.
    word=struct.pack('<I',cookie)
    return b''.join(b'\0'*4 if data[i:i+4]==word else data[i:i+4] for i in range(0,len(data),4))


@dataclass
class Setup:
    key: int
    name: str
    mesh_indices: list[int]
    groups: list[str]
    driven_bones: set[str]
    summary: str


@dataclass
class Source:
    path: str
    raw: bytes
    root: Block
    trailer: bytes
    setups: list[Setup]
    issues: list[str]

    @classmethod
    def load(cls,path):return cls.from_bytes(Path(path).read_bytes(),str(Path(path).resolve()))

    @classmethod
    def from_bytes(cls,data,path='<memory>'):
        root,trailer=read_blocks(data)
        require(root.build()+trailer==data,'Lossless round-trip failed.')
        obj,bone=names(root,23),names(root,25)
        require(len(set(obj))==len(obj) and len(set(bone))==len(bone),'Duplicate table names are ambiguous.')
        issues=[]
        unknown=sorted({b.kind for b in root.walk()}-KNOWN_KINDS)
        if unknown:issues.append('Unknown block kinds: '+', '.join(map(str,unknown)))
        if root.get(16)!=65536:issues.append('Unknown root version '+str(root.get(16)))
        for ns,buf,at in refs(root):
            require(uint(buf,at)<len(obj if ns=='object' else bone),f'Out-of-range {ns} reference.')
        for b in root.walk(21):
            n,wc,pal,start=skin_layout(b)
            # Validate all skin records, including zero influences.
            for count,slot,value in struct.iter_unpack('<HHf',b.body[start:]):
                require(count<=wc and slot<len(pal) and math.isfinite(value) and -0.0001<=value<=1.001,'Invalid physics skin record.')
        meshes=[i for i,b in enumerate(root.children) if b.kind in (5,27)]
        group_to_index={}
        for i in meshes:
            b=root.children[i]
            if b.kind==5:
                name=obj[b.get(16)]
                require(name not in group_to_index,'Duplicate simulation group '+name)
                group_to_index[name]=i
                maps=list(b.walk(7));skins=list(b.walk(21))
                require(len(skins)==1 and maps,'Simulation needs one skin block and vertex maps.')
                n=skins[0].get(16)
                require(b.get(20)==n,'Simulation point count mismatch.')
                for m in maps:
                    require(len(m.body)==m.get(16)*4,'Vertex map length mismatch.')
                    require(all(v<n for (v,) in struct.iter_unpack('<I',m.body)),'Vertex map outside solver array.')
                require(sorted(m.count for m in maps)==list(range(len(maps))),'Non-contiguous submesh ordinals.')
        graph={i:set() for i in meshes}
        for i in meshes:
            for b in root.children[i].walk(17):
                target=binding(b)
                require(target in group_to_index,'Missing bound proxy '+target)
                j=group_to_index[target];graph[i].add(j);graph[j].add(i)
        setups=[];seen=set()
        for start in meshes:
            if start in seen:continue
            pending=[start];component=set()
            while pending:
                i=pending.pop()
                if i in component:continue
                component.add(i);pending.extend(graph[i]-component)
            seen|=component;inds=sorted(component)
            groups=[obj[root.children[i].get(16)] for i in inds if root.children[i].kind==5]
            driven={bone[uint(b.body,at)] for i in inds for b in root.children[i].walk(29) for at in range(0,len(b.body),20)}-{'null'}
            # Pick an actual dependency target when available, not an S_ prefix rule.
            targets=[binding(b) for i in inds for b in root.children[i].walk(17)]
            label=next((x for x in groups if x in targets),groups[0] if groups else 'Companion')
            labelparts=[f'{obj[root.children[i].get(16)]}: {root.children[i].get(20):,}' for i in inds if root.children[i].kind==5]
            setups.append(Setup(start,label,inds,groups,driven,' | '.join(labelparts)+(f' | {len(driven)} driven bones' if driven else ' | cloth')))
        return cls(path,data,root,trailer,setups,issues)

    def fingerprint(self):
        return hashlib.sha256(canonical(self.root.build(),self.root.get(20))).hexdigest()


@dataclass
class Selection:
    source: Source
    setup_keys: list[int]
    group_renames: dict[str,str]=field(default_factory=dict)
    bone_renames: dict[str,str]=field(default_factory=dict)


@dataclass
class MergeResult:
    data: bytes
    source: Source
    warnings: list[str]
    provenance: list[dict]


def merge(selections,metadata_policy='strict',collision_policy='union'):
    require(selections,'Select at least one physics setup.')
    require(metadata_policy in ('strict','first'),'Invalid metadata policy.')
    require(collision_policy in ('union','first'),'Invalid collision policy.')
    active=[];known_groups=set();known_drivers=set();warnings=[];provenance=[]
    for selection in selections:
        if not selection.setup_keys:continue
        src=selection.source
        require(not src.issues,'Cannot merge '+Path(src.path).name+': '+'; '.join(src.issues))
        chosen=[s for s in src.setups if s.key in selection.setup_keys]
        require(len(chosen)==len(set(selection.setup_keys)),'Invalid setup selection.')
        indices={i for s in chosen for i in s.mesh_indices}
        groups=[selection.group_renames.get(n,n) for s in chosen for n in s.groups]
        require(not known_groups.intersection(groups),'Duplicate simulation groups: '+', '.join(sorted(known_groups.intersection(groups)))+'. Choose one setup or rename it and provide matching YOBJ geometry.')
        require(len(groups)==len(set(groups)),'Renames collapse separate groups into one.')
        known_groups.update(groups)
        for setup in chosen:
            drivers={selection.bone_renames.get(n,n) for n in setup.driven_bones}
            require(len(drivers)==len(setup.driven_bones),'Bone renames collapse distinct driven bones.')
            overlap=known_drivers&drivers
            require(not overlap,'Two simulations drive the same bones: '+', '.join(sorted(overlap)[:12])+'. Provide distinct chains and bone-name mappings.')
            known_drivers.update(drivers)
        root=copy.deepcopy(src.root)
        original_names=names(root,23)
        for k,rename in ((23,selection.group_renames),(25,selection.bone_renames)):
            current=names(root,k)
            require(set(rename)<=set(current),'Rename contains a name absent from its source.')
            renamed=[rename.get(n,n) for n in current]
            require(len(set(renamed))==len(renamed),'Renames create duplicate table names.')
            for leaf,n in zip(table(root,k).children,renamed):
                require(n and '\0' not in n and len(n.encode('ascii'))<=127,'Invalid/too-long physics name.')
                if name_text(leaf)!=n:rename_leaf(leaf,n)
        for b in root.walk(17):
            old=binding(b);new=selection.group_renames.get(old,old)
            raw=new.encode('ascii');b.head[12:140]=raw+b'\0'*(128-len(raw))
        require(all(b.kind in (5,27,1,23,25,32,36) for b in root.children),'Unrecognized top-level block semantics.')
        root.children=[b for i,b in enumerate(root.children) if b.kind not in (5,27) or i in indices]
        active.append((src,root,chosen))
        provenance.append({'source':src.path,'sha256':hashlib.sha256(src.raw).hexdigest(),'setups':[s.name for s in chosen],
                           'group_renames':selection.group_renames,'bone_renames':selection.bone_renames})
    require(active,'No physics setups selected.')
    out=copy.deepcopy(active[0][1])
    base_settings=bytes(out.head[16:20]+out.head[24:])
    for src,root,chosen in active[1:]:
        require(bytes(root.head[16:20]+root.head[24:])==base_settings,'Sources have different root settings.')
    # Extra kinds 32/36 are source-wide data whose indexing is not fully known.
    # Keep the first selected source's metadata, in place and without rewriting it.
    def extra(root):return b''.join(b.build() for b in root.children if b.kind in (32,36))
    first_extra=canonical(extra(active[0][1]),active[0][1].get(20))
    if first_extra and len(active[0][2])!=len(active[0][0].setups):
        require(metadata_policy=='first','Partial selection from a source with global metadata requires the explicit "First source only" metadata policy.')
        warnings.append('Global metadata was retained from a partially selected first source; it may refer to unselected content.')
    for src,root,chosen in active[1:]:
        this_extra=canonical(extra(root),root.get(20))
        if this_extra and this_extra!=first_extra:
            require(metadata_policy=='first','Additional source has different kinds 32/36 metadata. Use "First source only" explicitly to omit its source-wide metadata, or choose compatible inputs.')
            warnings.append('Omitted different source-wide metadata from '+Path(src.path).name+'. Its runtime meaning remains unverified.')
    obj_names=names(out,23);bone_names=names(out,25)
    collider_records=[];col_template=None;collider_groups={};mesh_blocks=[]
    fingerprints=set()
    for source_number,(src,root,chosen) in enumerate(active):
        old_obj=names(root,23);old_bone=names(root,25)
        # Namespace only actual collider identities; don't infer them from a C_ prefix.
        coll=table(root,1,True)
        collider_indices={b.count for b in coll.walk() if b.kind in (3,4)} if coll else set()
        om={};bm={}
        for i,leaf in enumerate(table(root,23).children):
            name=old_obj[i]
            if source_number and i in collider_indices:
                name=f'C{source_number+1}_{i}'
                while name in obj_names:name+='x'
            if name not in obj_names:
                entry=copy.deepcopy(leaf);rename_leaf(entry,name)
                table(out,23).children.append(entry);obj_names.append(name)
            om[i]=obj_names.index(name)
        for i,leaf in enumerate(table(root,25).children):
            name=old_bone[i]
            if name not in bone_names:
                table(out,25).children.append(copy.deepcopy(leaf));bone_names.append(name)
            bm[i]=bone_names.index(name)
        relocate(root,om,bm)
        mesh_blocks.extend(b for b in root.children if b.kind in (5,27))
        if src.fingerprint() in fingerprints:warnings.append('Equivalent physics source selected more than once: '+Path(src.path).name)
        fingerprints.add(src.fingerprint())
        if coll:
            require(coll.get(16)==0xffffffff,'Named collider collections need an unsupported reference rule.')
            if col_template is None:col_template=copy.deepcopy(coll);col_template.children=[]
            if collision_policy=='first' and source_number:
                warnings.append('Omitted collider pool from '+Path(src.path).name+' under the First source only collision policy.')
                continue
            for group in coll.children:
                require(group.kind==2 and group.get(16)==0 and all(c.kind in (3,4) for c in group.children),'Unsupported collider group structure.')
                key=(len(group.head),group.get(16),group.get(20))
                if key not in collider_groups:
                    ng=copy.deepcopy(group);ng.children=[];collider_groups[key]=ng;col_template.children.append(ng)
                collider_groups[key].children.extend(group.children)
    if len(active)>1 and collision_policy=='union':warnings.append('Both/all collision pools are included; combined collision behavior needs an in-game test.')
    for k in (23,25):table(out,k).set(16,len(table(out,k).children))
    extras=[b for b in out.children if b.kind in (32,36)]
    out.children=mesh_blocks+([col_template] if col_template else [])+[table(out,23),table(out,25)]+extras
    # Keeping source order preserves direct-cloth and companion relationships.
    data=out.build();result=Source.from_bytes(data,'<merged>')
    return MergeResult(data,result,list(dict.fromkeys(warnings)),provenance)
