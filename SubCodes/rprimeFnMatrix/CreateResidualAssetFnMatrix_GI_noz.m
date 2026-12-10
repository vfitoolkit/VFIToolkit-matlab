function [rprimeIndexes,rprimeProbs]=CreateResidualAssetFnMatrix_GI_noz(rprimeFn, n_d, d_gridvals, a1prime_vals, a1_gridvals, r_grid, rprimeFnParamsCell)
% For the grid interpolation layer with a residual asset and no exogenous state (no z, no e, no semiz).
% rprime=rprimeFn(d,a1prime,a1), evaluated at the (fine) a1prime values a1prime_vals, which is an array
% [N_d,N_a1prime,N_a1,...] (a1prime_vals already has whatever shape is wanted; a1 is the third dimension).
% If no d variable, just input n_d=0 and d_gridvals=[] (and a1prime_vals then has a singular first dimension).
% Only one standard endogenous state (a1) and one residual asset.
%
% Output is the 'lower' r grid point and the probability of that lower point (prob of upper point is
% just 1 minus this), both the same size as rprimeVals. The calculation of these from the values is
% exactly that of CreateResidualAssetFnMatrix_Case1.

N_d=prod(n_d);
l_d=length(n_d);
if N_d==0
    l_d=0;
end
if l_d>4
    error('Using GPU for the rprimeFn does not allow for more than four of d variable (you have length(n_d)>4)')
end
if size(a1_gridvals,2)>1
    error('Cannot yet do grid interpolation layer with residualasset when there is more than one standard asset')
end

a1vals=shiftdim(a1_gridvals,-2);

if l_d==0
    rprimeVals=arrayfun(rprimeFn, a1prime_vals, a1vals, rprimeFnParamsCell{:});
elseif l_d==1
    rprimeVals=arrayfun(rprimeFn, d_gridvals(:,1), a1prime_vals, a1vals, rprimeFnParamsCell{:});
elseif l_d==2
    rprimeVals=arrayfun(rprimeFn, d_gridvals(:,1),d_gridvals(:,2), a1prime_vals, a1vals, rprimeFnParamsCell{:});
elseif l_d==3
    rprimeVals=arrayfun(rprimeFn, d_gridvals(:,1),d_gridvals(:,2),d_gridvals(:,3), a1prime_vals, a1vals, rprimeFnParamsCell{:});
elseif l_d==4
    rprimeVals=arrayfun(rprimeFn, d_gridvals(:,1),d_gridvals(:,2),d_gridvals(:,3),d_gridvals(:,4), a1prime_vals, a1vals, rprimeFnParamsCell{:});
end

sizervals=size(rprimeVals);
rprimeVals=reshape(rprimeVals,[1,numel(rprimeVals)]);

%% Calcuate grid indexes and probs from the values (same as CreateResidualAssetFnMatrix_Case1)
r_griddiff=r_grid(2:end)-r_grid(1:end-1); % Distance between point and the next point

temp=r_grid-rprimeVals;
temp(temp>0)=1; % Equals 1 when a_grid is greater than aprimeVals

[~,rprimeIndexes]=max(temp,[],1); % Keep the dimension corresponding to aprimeVals, minimize over the a_grid dimension
% Note, this is going to find the 'first' grid point such that aprimeVals is smaller than or equal to that grid point
% This is the 'upper' grid point

% Switch to lower grid point index
rprimeIndexes=rprimeIndexes-1;
rprimeIndexes(rprimeIndexes==0)=1;

% Now, find the probabilities
rprime_residual=rprimeVals'-r_grid(rprimeIndexes);
% Probability of the 'lower' points
rprimeProbs=1-rprime_residual./r_griddiff(rprimeIndexes);

% Those points which tried to leave the top of the grid have probability 1 of the 'upper' point (0 of lower point)
offTopOfGrid=(rprimeVals>=r_grid(end));
rprimeProbs(offTopOfGrid)=0;
% Those points which tried to leave the bottom of the grid have probability 0 of the 'upper' point (1 of lower point)
offBottomOfGrid=(rprimeVals<=r_grid(1));
rprimeProbs(offBottomOfGrid)=1;

rprimeIndexes=reshape(rprimeIndexes,sizervals);
rprimeProbs=reshape(rprimeProbs,sizervals);

end
