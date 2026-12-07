function [VPathTree,PolicyPathTree,aprimeReferenceTree,lsdiag]=ValueFnOnUncertainTransPath_InfHorz(PricePath, ParamPath, T, T1, T2, pi_S, S_initial, V_final, Policy_final, Parameters, n_d,n_a,n_z, d_grid,a_grid,z_grid, pi_z, DiscountFactorParamNames, ReturnFn, transpathoptions, vfoptions)
% The value fn and policy on every node of the tree of an uncertain transition path, given the prices.
% See UncertainTransPathTree for the aggregate shock S (pi_S, T1, T2, S_initial), the tree, and the forms PricePath and
% ParamPath can take (a parameter that depends on S is N_S-by-T).
%
% V_final and Policy_final are structures with one field per S, V_final.S1, V_final.S2, ...: the value fn and policy
% of the final stationary eqm of each S. Every node in period T is at the final stationary eqm of its S. Only the S
% that some history can be in at period T are needed.
%
% Households know pi_S: at a node whose children differ (a branching node, which is a period t with T1<=t<=T2), the
% next period value fn is the expectation over the children, sum_{S'} pi_S(S_t,S') V_{t+1,S'}. Everywhere else the
% next period is a single node, and the tree is solved one segment (a chain of single-child nodes) at a time, each an
% ordinary deterministic transition solved by ValueFnOnTransPath_InfHorz.
%
% DISCOUNT FACTORS READ AT THE CHILD. A name in DiscountFactorParamNames is read at the node, as on a deterministic
% path (a parameter that depends on S at the node's own S). A name ending in _tplus1, e.g. 'm_tplus1', is name read at
% the NEXT node: a stochastic discount factor, such as m=beta*C_tminus1/C, the discount from the parent into the node.
% name must be a price in PricePath or a parameter in ParamPath (either can depend on S). At a branching node it goes
% inside the expectation, next period value fn sum_{S'} pi_S(S_t,S') m_{S'} V_{t+1,S'}; at a node with one child it
% is the child's value, so on a single history it is a deterministic path with m shifted back one period.
% A name ending in _Etplus1, e.g. 'x_Etplus1', is known at the node: the expectation of x over the children,
% sum_{S'} pi_S(S_t,S') x_{S'}, which multiplies the expectation of the next period value fn (at a node with one child
% it is the child's value, and at a period T node the node's own). x must be a price or a ParamPath parameter.
%
% _tminus1 IN THE ReturnFn OR DISCOUNT FACTOR, of a price or ParamPath parameter: the value at the parent node, and
% transpathoptions.initialvalues at the period 1 node. A _tplus1 in the ReturnFn is refused.
%
% Outputs are the same shape as those of ValueFnOnTransPath_InfHorz, with the last dimension being the nodes of the
% tree instead of the periods: e.g. VPathTree is [n_a,n_z,nNodes]. The value fn of history h in period t is
% VPathTree(:,:,Tree.histories(h,t)), where Tree=UncertainTransPathTree(T,T1,T2,pi_S,S_initial).
%
% Semi-exogenous states (vfoptions.n_semiz, semiz_grid, SemiExoStateFn), as for ValueFnOnTransPath_InfHorz: VPathTree
% is then [n_a,n_semiz,n_z,nNodes]. At a branching node the semi-exogenous transition is the node's, and the expectation
% over the children is of the children's [n_a,n_semiz,n_z] value fns. Local search is not implemented with them.

if ~exist('transpathoptions','var')
    transpathoptions=struct();
end
if ~exist('vfoptions','var')
    vfoptions=struct();
end
% LOCAL SEARCH, as in ValueFnOnTransPath_InfHorz: vfoptions.localsearch=1 is IGNORED here, with a warning, because a
% single backward pass has no verification sweep to certify a restricted answer against; localsearch=2 forces it, each
% segment's window centred on staying put. UncertainTransitionPath_InfHorz, which does certify, carries a reference
% per node across its general eqm iterations in the INTERNAL vfoptions.aprimeReferenceTree ([N_dref*N_a*N_ze,nNodes],
% column k the reference of node k; the period T nodes are never read), and vfoptions.localsearchseed=1 (also internal)
% makes a standard sweep build one. The third and fourth outputs are then the reference this pass leaves behind, and
% lsdiag (the edge counts over every segment, which the ratchet on nlocalsearch reads).
if ~isfield(vfoptions,'localsearch')
    vfoptions.localsearch=0;
end
if ~isfield(vfoptions,'localsearchseed')
    vfoptions.localsearchseed=0;
end
if vfoptions.localsearch==1
    warning(['ValueFnOnUncertainTransPath_InfHorz: vfoptions.localsearch=1 is IGNORED here and the value and policy ' ...
        'are computed with a full unrestricted search, as in ValueFnOnTransPath_InfHorz. Set vfoptions.localsearch=2 ' ...
        'to force the restricted search anyway.'])
    vfoptions.localsearch=0;
elseif vfoptions.localsearch>2
    error('vfoptions.localsearch must be 0, 1 (ignored here, with a warning) or 2 (forced)')
end
userefTree=0;
if vfoptions.localsearch==2 && isfield(vfoptions,'aprimeReferenceTree') && ~isempty(vfoptions.aprimeReferenceTree)
    userefTree=1;
end
% Shocks that vary over the path, given as grids, would have to be cut into the dates of each segment; not implemented.
% (Shocks given by vfoptions.ExogShockFn/EiidShockFn whose parameters are in ParamPath are fine, as ParamPath is.)
if ndims(pi_z)==3 || ndims(z_grid)==3 || (ndims(z_grid)==2 && size(z_grid,2)>1 && size(z_grid,1)==sum(n_z) && ~all(size(z_grid)==[prod(n_z),length(n_z)]))
    error('ValueFnOnUncertainTransPath_InfHorz: z_grid and pi_z that vary over the path are not implemented for uncertain transition paths')
end
if isfield(vfoptions,'pi_e') && size(vfoptions.pi_e,2)>1
    error('ValueFnOnUncertainTransPath_InfHorz: an e (vfoptions.pi_e) that varies over the path is not implemented for uncertain transition paths')
end

%% The tree, and the prices and parameters on it
[Tree,PricePathNodes,ParamPathNodes]=UncertainTransPathTree(T,T1,T2,pi_S,S_initial,PricePath,ParamPath,transpathoptions);
PricePathNames=fieldnames(PricePathNodes);
ParamPathNames=fieldnames(ParamPathNodes);
nNodes=Tree.nNodes;

%% _tminus1 of a price or ParamPath parameter in the ReturnFn or discount factor: the value at the parent node
% Each segment is solved by ValueFnOnTransPath_InfHorz, which takes the _tminus1 within the segment from the period
% before, and in the first period of the segment from transpathoptions.initialvalues. So each segment is given, as its
% initialvalues, the values at its parent node (the segment of the period 1 node keeps the user's initialvalues).
% Only the names that are used with _tminus1 are set.
ReturnFnInputNames=getAnonymousFnInputNames(ReturnFn);
if ischar(DiscountFactorParamNames)
    DiscountFactorParamNames={DiscountFactorParamNames};
end
tempnames=[ReturnFnInputNames(:);DiscountFactorParamNames(:)];
VFtminus1Names={}; % the prices and ParamPath parameters used with _tminus1 in the ReturnFn or discount factor
for nn=1:length(tempnames)
    if length(tempnames{nn})>8 && strcmp(tempnames{nn}(end-7:end),'_tminus1') && any(strcmp(tempnames{nn}(1:end-8),[PricePathNames;ParamPathNames]))
        VFtminus1Names=[VFtminus1Names,{tempnames{nn}(1:end-8)}];
    end
end
VFtminus1Names=unique(VFtminus1Names);

%% Discount factors read at the child (name_tplus1), their product at each node; and their expectation at the node (name_Etplus1)
% name_tplus1 takes a different value at each child, and goes inside the expectation over the children.
% name_Etplus1 is known at the node: the expectation over the children of name, sum_c nodecondprob(c)*name_c (at a node
% with one child it is the child's value, and at a period T node the node's own). It multiplies the expectation.
DFchildNames={}; % the name of each discount factor read at the child, without the _tplus1
DFnodeNames={}; % the discount factors read at the node (including the name_Etplus1, which within a segment are ParamPath entries of their own)
DFENames={}; % the name of each discount factor that is the expectation at the node, without the _Etplus1
for DFparam_c=1:length(DiscountFactorParamNames)
    if length(DiscountFactorParamNames{DFparam_c})>8 && strcmp(DiscountFactorParamNames{DFparam_c}(end-7:end),'_Etplus1')
        DFENames=[DFENames,{DiscountFactorParamNames{DFparam_c}(1:end-8)}];
        DFnodeNames=[DFnodeNames,DiscountFactorParamNames(DFparam_c)];
    elseif endsWith(DiscountFactorParamNames{DFparam_c},'_tplus1')
        DFchildNames=[DFchildNames,{DiscountFactorParamNames{DFparam_c}(1:end-7)}];
    else
        DFnodeNames=[DFnodeNames,DiscountFactorParamNames(DFparam_c)];
    end
end
DFEvals=struct(); % DFEvals.(name), 1-by-nNodes: the expectation at each node of name in the next period
for DFparam_c=1:length(DFENames)
    nm=DFENames{DFparam_c};
    if any(strcmp([nm,'_Etplus1'],[PricePathNames;ParamPathNames]))
        error('ValueFnOnUncertainTransPath_InfHorz: %s_Etplus1 is in DiscountFactorParamNames and is also the name of a price or ParamPath parameter; rename the parameter',nm)
    end
    if any(strcmp(nm,PricePathNames))
        tempvals=PricePathNodes.(nm);
    elseif any(strcmp(nm,ParamPathNames))
        tempvals=ParamPathNodes.(nm);
    else
        error('ValueFnOnUncertainTransPath_InfHorz: DiscountFactorParamNames contains %s_Etplus1, but %s is not in PricePath or ParamPath (its expectation over the children needs a value at each node)',nm,nm)
    end
    if size(tempvals,1)>1
        error('ValueFnOnUncertainTransPath_InfHorz: DiscountFactorParamNames contains %s_Etplus1, but %s is not a scalar',nm,nm)
    end
    DFEvals.(nm)=tempvals; % a period T node: its own value
    for kk=1:nNodes
        if Tree.nodenchild(kk)>0
            children=Tree.nodefirstchild(kk):(Tree.nodefirstchild(kk)+Tree.nodenchild(kk)-1);
            DFEvals.(nm)(kk)=sum(reshape(Tree.nodecondprob(children),1,[]).*tempvals(children));
        end
    end
end
DFchildvals=ones(1,nNodes); % at each node, the product of the discount factors read at the child, at their values at that node
for DFparam_c=1:length(DFchildNames)
    if any(strcmp(DFchildNames{DFparam_c},DFnodeNames))
        error('ValueFnOnUncertainTransPath_InfHorz: DiscountFactorParamNames contains both %s and %s_tplus1; %s would be applied twice, at the node and at the child',DFchildNames{DFparam_c},DFchildNames{DFparam_c},DFchildNames{DFparam_c})
    end
    if any(strcmp(DFchildNames{DFparam_c},PricePathNames))
        DFchildvals=DFchildvals.*PricePathNodes.(DFchildNames{DFparam_c});
    elseif any(strcmp(DFchildNames{DFparam_c},ParamPathNames))
        DFchildvals=DFchildvals.*ParamPathNodes.(DFchildNames{DFparam_c});
    else
        error('ValueFnOnUncertainTransPath_InfHorz: DiscountFactorParamNames contains %s_tplus1, but %s is not in PricePath or ParamPath (a discount factor read at the child must take a value at each node)',DFchildNames{DFparam_c},DFchildNames{DFparam_c})
    end
end
if ~isempty(DFchildNames)
    if isfield(vfoptions,'exoticpreferences') && ~strcmp(vfoptions.exoticpreferences,'None')
        error('ValueFnOnUncertainTransPath_InfHorz: a discount factor read at the child (_tplus1 in DiscountFactorParamNames) is not implemented with vfoptions.exoticpreferences')
    end
    % Within a segment, the discount factors read at the child go in as one extra parameter, in each period the
    % product at the next node of the segment
    if any(strcmp('DFtplus1_UncertainTPath',[PricePathNames;ParamPathNames]))
        error('ValueFnOnUncertainTransPath_InfHorz: DFtplus1_UncertainTPath is a name used internally, please rename your parameter')
    end
    DiscountFactorParamNames=[DFnodeNames,{'DFtplus1_UncertainTPath'}];
end

%% name_Etplus1 in the ReturnFn (of a price or a ParamPath parameter): known at the node, the expectation over the children of
% name, sum_c nodecondprob(c)*name_c (at a node with one child the child's value, at a period T node the node's own), as for
% the discount factor. Within a segment it goes in as a ParamPath entry of its own. (A ReturnFn cannot use _tplus1.)
RFENames={}; % the names whose _Etplus1 the ReturnFn uses, without the _Etplus1
for nn=1:length(ReturnFnInputNames)
    if length(ReturnFnInputNames{nn})>8 && strcmp(ReturnFnInputNames{nn}(end-7:end),'_Etplus1') && ~any(strcmp(ReturnFnInputNames{nn},[PricePathNames;ParamPathNames]))
        RFENames=[RFENames,{ReturnFnInputNames{nn}(1:end-8)}];
    end
end
RFEvals=struct(); % RFEvals.(name), k-by-nNodes: the expectation at each node of name in the next period
for pp=1:length(RFENames)
    nm=RFENames{pp};
    if any(strcmp(nm,PricePathNames))
        tempvals=PricePathNodes.(nm);
    elseif any(strcmp(nm,ParamPathNames))
        tempvals=ParamPathNodes.(nm);
    else
        error('ValueFnOnUncertainTransPath_InfHorz: the ReturnFn uses %s_Etplus1, but %s is not in PricePath or ParamPath (the ReturnFn can only use _Etplus1 of a price or a ParamPath parameter)',nm,nm)
    end
    RFEvals.(nm)=tempvals; % a period T node: its own value
    for kk=1:nNodes
        if Tree.nodenchild(kk)>0
            children=Tree.nodefirstchild(kk):(Tree.nodefirstchild(kk)+Tree.nodenchild(kk)-1);
            RFEvals.(nm)(:,kk)=sum(reshape(Tree.nodecondprob(children),1,[]).*tempvals(:,children),2);
        end
    end
    % ValueFnOnTransPath checks that every ReturnFn input is in Parameters before it reads ParamPath, so put name_Etplus1 there too;
    % within each segment its ParamPath entry (set below) overwrites it every period
    Parameters.([nm,'_Etplus1'])=RFEvals.(nm)(:,1);
end

finalS=unique(Tree.nodeS(Tree.nodedate==T));
for ii=1:length(finalS)
    if ~isfield(V_final,['S',num2str(finalS(ii))]) || ~isfield(Policy_final,['S',num2str(finalS(ii))])
        error('ValueFnOnUncertainTransPath_InfHorz: V_final and Policy_final need a field S%i (a history can be in S=%i in period T)',finalS(ii),finalS(ii))
    end
end
Vshape=size(V_final.(['S',num2str(finalS(1))]));
Policyshape=size(Policy_final.(['S',num2str(finalS(1))]));
NV=prod(Vshape);
NPolicy=prod(Policyshape);

VPathTree=zeros(NV,nNodes);
PolicyPathTree=zeros(NPolicy,nNodes);
Vpershape=[];
Policypershape=[];
aprimeReferenceTree=[];
if userefTree==1
    aprimeReferenceTree=vfoptions.aprimeReferenceTree; % the period T columns are never read, and stay as given
end
lsdiag=[];
if userefTree==1
    lsdiag.movemax=0; lsdiag.nedge=0; lsdiag.ntotal=0;
end

%% Backward over the segments: a child segment always has a larger number than its parent
for ss=Tree.nSeg:-1:1
    segnodes=Tree.segnodes{ss};
    L=length(segnodes);
    endnode=segnodes(end);
    if Tree.nodenchild(endnode)==0
        % The segment runs to period T, where it is at the final stationary eqm of its S
        Tseg=L;
        segnodes_ext=segnodes;
        V_final_seg=V_final.(['S',num2str(Tree.nodeS(endnode))]);
        Policy_final_seg=Policy_final.(['S',num2str(Tree.nodeS(endnode))]);
    else
        % The segment ends at a branching node: the next period value fn is the expectation over its children. It goes
        % in as the period Tseg=L+1 value fn of a transition of L+1 periods, of which the first L are this segment. The
        % prices and parameters of that extra period are never used (V_final is given), so it repeats the last node.
        Tseg=L+1;
        segnodes_ext=[segnodes,endnode];
        children=Tree.nodefirstchild(endnode):(Tree.nodefirstchild(endnode)+Tree.nodenchild(endnode)-1);
        % nodecondprob is the pi_S of each child given this node; pruning means every one is positive, so no 0*(-Inf).
        % The discount factors read at the child go inside the expectation (all ones when there are none).
        V_final_seg=reshape(sum(VPathTree(:,children).*(reshape(Tree.nodecondprob(children),1,[]).*DFchildvals(children)),2),Vshape);
        Policy_final_seg=reshape(PolicyPathTree(:,children(1)),Policyshape); % only stored in period Tseg, which is dropped
    end
    PricePath_seg=struct();
    for pp=1:length(PricePathNames)
        PricePath_seg.(PricePathNames{pp})=PricePathNodes.(PricePathNames{pp})(segnodes_ext);
    end
    ParamPath_seg=struct();
    for pp=1:length(ParamPathNames)
        ParamPath_seg.(ParamPathNames{pp})=ParamPathNodes.(ParamPathNames{pp})(segnodes_ext);
    end
    if ~isempty(DFchildNames)
        % Period k of the segment discounts with the value at its next node, segnodes(k+1). At the last node there is
        % none: a branching node has them inside V_final_seg, and a period T node is V_final (never computed).
        ParamPath_seg.DFtplus1_UncertainTPath=ones(1,Tseg);
        ParamPath_seg.DFtplus1_UncertainTPath(1:L-1)=DFchildvals(segnodes(2:L));
    end
    % name_Etplus1: the expectation at each node of the segment (the extra period of a segment that ends at a branching
    % node repeats the last node, and is never used)
    for DFparam_c=1:length(DFENames)
        ParamPath_seg.([DFENames{DFparam_c},'_Etplus1'])=DFEvals.(DFENames{DFparam_c})(segnodes_ext);
    end
    for pp=1:length(RFENames)
        ParamPath_seg.([RFENames{pp},'_Etplus1'])=RFEvals.(RFENames{pp})(:,segnodes_ext);
    end
    % _tminus1 in the first period of the segment: the value at its parent node
    transpathoptions_seg=transpathoptions;
    if Tree.segparent(ss)>0 && ~isempty(VFtminus1Names)
        for pp=1:length(VFtminus1Names)
            if any(strcmp(VFtminus1Names{pp},PricePathNames))
                transpathoptions_seg.initialvalues.(VFtminus1Names{pp})=PricePathNodes.(VFtminus1Names{pp})(:,Tree.segparent(ss))';
            else
                transpathoptions_seg.initialvalues.(VFtminus1Names{pp})=ParamPathNodes.(VFtminus1Names{pp})(:,Tree.segparent(ss))';
            end
        end
    end

    % The local search reference of the segment's periods 1,...,Tseg-1 (the period Tseg value fn is given): all its
    % nodes when it ends at a branching node, all but the period T node when it runs to T
    refnodes=segnodes_ext(1:Tseg-1);
    vfoptions_seg=vfoptions;
    if isfield(vfoptions_seg,'aprimeReferenceTree')
        vfoptions_seg=rmfield(vfoptions_seg,'aprimeReferenceTree');
    end
    if userefTree==1
        vfoptions_seg.aprimeReferencePath=vfoptions.aprimeReferenceTree(:,refnodes);
    end

    [VPath_seg,PolicyPath_seg,aprimeReferencePath_seg,lsdiag_seg]=ValueFnOnTransPath_InfHorz(PricePath_seg, ParamPath_seg, Tseg, gpuArray(V_final_seg), Policy_final_seg, Parameters, n_d,n_a,n_z, d_grid,a_grid,z_grid, pi_z, DiscountFactorParamNames, ReturnFn, transpathoptions_seg, vfoptions_seg);

    if ~isempty(aprimeReferencePath_seg)
        if isempty(aprimeReferenceTree)
            aprimeReferenceTree=zeros(size(aprimeReferencePath_seg,1),nNodes,'gpuArray');
        end
        aprimeReferenceTree(:,refnodes)=aprimeReferencePath_seg;
    end
    if ~isempty(lsdiag_seg)
        lsdiag.movemax=max(lsdiag.movemax,lsdiag_seg.movemax);
        lsdiag.nedge=lsdiag.nedge+lsdiag_seg.nedge;
        lsdiag.ntotal=lsdiag.ntotal+lsdiag_seg.ntotal;
    end

    if isempty(Vpershape)
        temp=size(VPath_seg);
        Vpershape=temp(1:end-1);
        temp=size(PolicyPath_seg);
        Policypershape=temp(1:end-1);
    end
    VPath_seg=gather(reshape(VPath_seg,[NV,Tseg]));
    PolicyPath_seg=gather(reshape(PolicyPath_seg,[NPolicy,Tseg]));
    VPathTree(:,segnodes)=VPath_seg(:,1:L);
    PolicyPathTree(:,segnodes)=PolicyPath_seg(:,1:L);
end

%% Same shape as ValueFnOnTransPath_InfHorz, with the nodes in place of the periods
VPathTree=reshape(VPathTree,[Vpershape,nNodes]);
PolicyPathTree=reshape(PolicyPathTree,[Policypershape,nNodes]);

end
