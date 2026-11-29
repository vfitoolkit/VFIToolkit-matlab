function [V,Policy3]=ValueFnIter_FHorz_ExpAssetuSemiExo_noa1_e_raw(n_d1,n_d2,n_d3,n_a2,n_z,n_semiz,n_e,n_u,N_j, d12_gridvals, d2_gridvals, d3_grid, a2_grid, z_gridvals_J, semiz_gridvals_J, e_gridvals_J, u_gridvals, pi_z_J, pi_semiz_J, pi_e_J, pi_u, ReturnFn, aprimeFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, aprimeFnParamNames, vfoptions)
% noa1 version of ValueFnIter_FHorz_ExpAssetuSemiExo_e_raw (d1, z, e, with u).
% Policy3 stores (d1, d2, d3) -- no a1prime channel since noa1.

n_bothz=[n_semiz,n_z];

N_d1=prod(n_d1);
N_d2=prod(n_d2);
N_d12=N_d1*N_d2;
N_d3=prod(n_d3);
N_a2=prod(n_a2);
N_a=N_a2;
a2_gridvals=CreateGridvals(n_a2,a2_grid,1); % the CreateReturnFnMatrix_* commands want gridvals ([N_a2-by-l_a2]), not the stacked a2_grid.
% (These are the same array when there is only one experience asset, which is why passing a2_grid worked until l_a2=2.)
N_semiz=prod(n_semiz);
N_z=prod(n_z);
N_bothz=prod(n_bothz);
N_e=prod(n_e);
N_u=prod(n_u);

V=zeros(N_a,N_bothz,N_e,N_j,'gpuArray');
Policy3=zeros(3,N_a,N_bothz,N_e,N_j,'gpuArray');

pi_u=shiftdim(pi_u,-2); % put it into third dimension

%%
bothz_gridvals_J=[repmat(semiz_gridvals_J,N_z,1,1),repelem(z_gridvals_J,N_semiz,1,1)];

n_d=[n_d1,n_d2,n_d3];
d123_gridvals=[repmat(d12_gridvals,N_d3,1),repelem(CreateGridvals(n_d3,d3_grid,1),N_d12,1)];

if vfoptions.lowmemory>0
    special_n_e=ones(1,length(n_e));
end
if vfoptions.lowmemory==2
    special_n_semiz=[n_semiz,ones(1,length(n_z))];
elseif vfoptions.lowmemory==3
    special_n_bothz=ones(1,length(n_semiz)+length(n_z));
end

V_ford3_jj=zeros(N_a,N_bothz,N_e,N_d3,'gpuArray');
Policy_ford3_jj=zeros(N_a,N_bothz,N_e,N_d3,'gpuArray');

%% j=N_j
ReturnFnParamsCell=CreateCellFromParams(Parameters, ReturnFnParamNames,N_j);

if ~isfield(vfoptions,'V_Jplus1')
    if vfoptions.lowmemory==0
        ReturnMatrix=CreateReturnFnMatrix_Case2_Disc_e(ReturnFn, n_d, n_a2, n_bothz, n_e, d123_gridvals, a2_gridvals, bothz_gridvals_J(:,:,N_j), e_gridvals_J(:,:,N_j), ReturnFnParamsCell);
        [Vtemp,maxindex]=max(ReturnMatrix,[],1);
        V(:,:,:,N_j)=Vtemp;
        d12_ind=rem(maxindex-1,N_d12)+1;
        Policy3(1,:,:,:,N_j)=rem(d12_ind-1,N_d1)+1; % d1
        Policy3(2,:,:,:,N_j)=ceil(d12_ind/N_d1);    % d2
        Policy3(3,:,:,:,N_j)=ceil(maxindex/N_d12);  % d3
    elseif vfoptions.lowmemory==1
        for e_c=1:N_e
            e_val=e_gridvals_J(e_c,:,N_j);
            ReturnMatrix_e=CreateReturnFnMatrix_Case2_Disc_e(ReturnFn, n_d, n_a2, n_bothz, special_n_e, d123_gridvals, a2_gridvals, bothz_gridvals_J(:,:,N_j), e_val, ReturnFnParamsCell);
            [Vtemp,maxindex]=max(ReturnMatrix_e,[],1);
            V(:,:,e_c,N_j)=Vtemp;
            d12_ind=rem(maxindex-1,N_d12)+1;
            Policy3(1,:,:,e_c,N_j)=rem(d12_ind-1,N_d1)+1;
            Policy3(2,:,:,e_c,N_j)=ceil(d12_ind/N_d1);
            Policy3(3,:,:,e_c,N_j)=ceil(maxindex/N_d12);
        end
    elseif vfoptions.lowmemory==2
        for z_c=1:N_z
            semizblock=(z_c-1)*N_semiz+(1:N_semiz);
            z_val=bothz_gridvals_J(semizblock,:,N_j);
            for e_c=1:N_e
                e_val=e_gridvals_J(e_c,:,N_j);
                ReturnMatrix_ze=CreateReturnFnMatrix_Case2_Disc_e(ReturnFn, n_d, n_a2, special_n_semiz, special_n_e, d123_gridvals, a2_gridvals, z_val, e_val, ReturnFnParamsCell);
                [Vtemp,maxindex]=max(ReturnMatrix_ze,[],1);
                V(:,semizblock,e_c,N_j)=shiftdim(Vtemp,1);
                d12_ind=rem(maxindex-1,N_d12)+1;
                Policy3(1,:,semizblock,e_c,N_j)=rem(d12_ind-1,N_d1)+1;
                Policy3(2,:,semizblock,e_c,N_j)=ceil(d12_ind/N_d1);
                Policy3(3,:,semizblock,e_c,N_j)=ceil(maxindex/N_d12);
            end
        end
    elseif vfoptions.lowmemory==3
        for e_c=1:N_e
            e_val=e_gridvals_J(e_c,:,N_j);
            for z_c=1:N_bothz
                z_val=bothz_gridvals_J(z_c,:,N_j);
                ReturnMatrix_ze=CreateReturnFnMatrix_Case2_Disc_e(ReturnFn, n_d, n_a2, special_n_bothz, special_n_e, d123_gridvals, a2_gridvals, z_val, e_val, ReturnFnParamsCell);
                [Vtemp,maxindex]=max(ReturnMatrix_ze,[],1);
                V(:,z_c,e_c,N_j)=Vtemp;
                d12_ind=rem(maxindex-1,N_d12)+1;
                Policy3(1,:,z_c,e_c,N_j)=rem(d12_ind-1,N_d1)+1;
                Policy3(2,:,z_c,e_c,N_j)=ceil(d12_ind/N_d1);
                Policy3(3,:,z_c,e_c,N_j)=ceil(maxindex/N_d12);
            end
        end
    end
else
    aprimeFnParamsVec=CreateVectorFromParams(Parameters, aprimeFnParamNames,N_j);
    [a2primeIndex,a2primeProbs]=CreateExperienceAssetuFnMatrix(aprimeFn, n_d2, n_a2, n_u, d2_gridvals, a2_grid, u_gridvals, aprimeFnParamsVec,2); % [N_d2,N_a2,N_u]
    if length(n_a2)==2
        % l_a2==2: the builder returns PER-DIM FACTORED output with the a2-dim index leading.
        % Pull out the two lower indexes and their probs, each shaped exactly as the l_a2==1
        % a2primeIndex/a2primeProbs would be, then Kron-fold the four corners of the a2 lattice.
        % a2k_ll/_hl/_lh/_hh are drop-in replacements for (a2primeIndex) and (a2primeIndex+1),
        % and pr_1/pr_2 for a2primeProbs, so every site below reads the same as the l_a2==1 one.
        n_a2_1=n_a2(1);
        loIdx_1=reshape(a2primeIndex(1,:),[N_d2,N_a2,N_u]);
        loIdx_2=reshape(a2primeIndex(2,:),[N_d2,N_a2,N_u]);
        pr_1=reshape(a2primeProbs(1,:),[N_d2,N_a2,N_u]);
        pr_2=reshape(a2primeProbs(2,:),[N_d2,N_a2,N_u]);
        a2k_ll=loIdx_1+n_a2_1*(loIdx_2-1);
        a2k_hl=(loIdx_1+1)+n_a2_1*(loIdx_2-1);
        a2k_lh=loIdx_1+n_a2_1*loIdx_2;
        a2k_hh=(loIdx_1+1)+n_a2_1*loIdx_2;
        prob_1=pr_1;
        prob_2=pr_2;
    end
    if length(n_a2)==1
        aprimeIndex=a2primeIndex;
        aprimeplus1Index=a2primeIndex+1;
        aprimeProbs=repmat(a2primeProbs,1,1,1,N_bothz); % [N_d2,N_a2,N_u,N_bothz]
    else
        aprime_ll=a2k_ll;
        aprime_hl=a2k_hl;
        aprime_lh=a2k_lh;
        aprime_hh=a2k_hh;
        prob_1=repmat(pr_1,1,1,1,N_bothz);
        prob_2=repmat(pr_2,1,1,1,N_bothz);
    end

    EVpre=sum(reshape(vfoptions.V_Jplus1,[N_a,N_bothz,N_e]).*shiftdim(pi_e_J(:,N_j+1),-2),3);

    DiscountFactorParamsVec=CreateVectorFromParams(Parameters, DiscountFactorParamNames,N_j);
    DiscountFactorParamsVec=prod(DiscountFactorParamsVec);

    if vfoptions.lowmemory==0
        for d3_c=1:N_d3
            d123_gridvals_val=[d12_gridvals,repelem(d3_grid(d3_c),N_d12,1)];
            pi_bothz=kron(pi_z_J(:,:,N_j),pi_semiz_J(:,:,d3_c,N_j));

            ReturnMatrix_d3=CreateReturnFnMatrix_Case2_Disc_e(ReturnFn, [n_d1,n_d2,1], n_a2, n_bothz, n_e, d123_gridvals_val, a2_gridvals, bothz_gridvals_J(:,:,N_j), e_gridvals_J(:,:,N_j), ReturnFnParamsCell);

            EVinf=(EVpre==-Inf);
            EV=EVpre;
            EV(EVinf)=-1e250; % stop -Inf*0 -> NaN inside the product
            EV=EV*pi_bothz';
            EV(EVinf*(pi_bothz'>0)>0)=-Inf; % exact -Inf restoration
            EV=reshape(EV,[N_a,1,N_bothz]);

            if length(n_a2)==1
                EV1=reshape(EV(aprimeIndex,:),[N_d2,N_a2,N_u,N_bothz]);
                EV2=reshape(EV(aprimeplus1Index,:),[N_d2,N_a2,N_u,N_bothz]);

                skipinterp=(EV1==EV2);
                aprimeProbs_d3=aprimeProbs; % fresh per d3: skipinterp varies with d3_c, so the zeroing must not accumulate
                aprimeProbs_d3(skipinterp)=0;

                EV=EV1.*aprimeProbs_d3+EV2.*(1-aprimeProbs_d3);
                EV(aprimeProbs_d3==0)=EV2(aprimeProbs_d3==0); % includes the skipinterp positions; a zero weight against an infinite node gives 0*(-Inf)=NaN
                EV(aprimeProbs_d3==1)=EV1(aprimeProbs_d3==1);
            else
                % l_a2==2: nested 2-corner interp over the four a2 corners, with skipinterp at each level
                % and per-contribution NaN cleanup so a zero weight against an infinite node (0*(-Inf)=NaN)
                % does not poison the sum.
                V_ll=reshape(EV(aprime_ll,:),[N_d2,N_a2,N_u,N_bothz]);
                V_hl=reshape(EV(aprime_hl,:),[N_d2,N_a2,N_u,N_bothz]);
                V_lh=reshape(EV(aprime_lh,:),[N_d2,N_a2,N_u,N_bothz]);
                V_hh=reshape(EV(aprime_hh,:),[N_d2,N_a2,N_u,N_bothz]);
                % inner level: interpolate over the a2_1 dimension, at each a2_2 corner
                p1_lo=prob_1; p1_lo(V_ll==V_hl)=0;
                c_ll=p1_lo.*V_ll; c_ll(isnan(c_ll))=0;
                c_hl=(1-p1_lo).*V_hl; c_hl(isnan(c_hl))=0;
                EV_lo=c_ll+c_hl;
                p1_hi=prob_1; p1_hi(V_lh==V_hh)=0;
                c_lh=p1_hi.*V_lh; c_lh(isnan(c_lh))=0;
                c_hh=(1-p1_hi).*V_hh; c_hh(isnan(c_hh))=0;
                EV_hi=c_lh+c_hh;
                % outer level: interpolate those two over the a2_2 dimension
                p2=prob_2; p2(EV_lo==EV_hi)=0;
                c_lo=p2.*EV_lo; c_lo(isnan(c_lo))=0;
                c_hi=(1-p2).*EV_hi; c_hi(isnan(c_hi))=0;
                EV=c_lo+c_hi;
            end
            EV=EV.*pi_u; EV(isnan(EV))=0; % a zero pi_u against an infinite node gives 0*(-Inf)=NaN, so zero the term BEFORE summing
            EV=squeeze(sum(EV,3)); % (d2,a2,bothz)

            entireRHS_d3=ReturnMatrix_d3+DiscountFactorParamsVec*repelem(EV,N_d1,1,1);

            [Vtemp,maxindex]=max(entireRHS_d3,[],1);
            V_ford3_jj(:,:,:,d3_c)=shiftdim(Vtemp,1);
            Policy_ford3_jj(:,:,:,d3_c)=shiftdim(maxindex,1);
        end
    elseif vfoptions.lowmemory==1
        for d3_c=1:N_d3
            d123_gridvals_val=[d12_gridvals,repelem(d3_grid(d3_c),N_d12,1)];
            pi_bothz=kron(pi_z_J(:,:,N_j),pi_semiz_J(:,:,d3_c,N_j));

            EVinf=(EVpre==-Inf);
            EV=EVpre;
            EV(EVinf)=-1e250; % stop -Inf*0 -> NaN inside the product
            EV=EV*pi_bothz';
            EV(EVinf*(pi_bothz'>0)>0)=-Inf; % exact -Inf restoration
            EV=reshape(EV,[N_a,1,N_bothz]);

            if length(n_a2)==1
                EV1=reshape(EV(aprimeIndex,:),[N_d2,N_a2,N_u,N_bothz]);
                EV2=reshape(EV(aprimeplus1Index,:),[N_d2,N_a2,N_u,N_bothz]);

                skipinterp=(EV1==EV2);
                aprimeProbs_d3=aprimeProbs; % fresh per d3: skipinterp varies with d3_c, so the zeroing must not accumulate
                aprimeProbs_d3(skipinterp)=0;

                EV=EV1.*aprimeProbs_d3+EV2.*(1-aprimeProbs_d3);
                EV(aprimeProbs_d3==0)=EV2(aprimeProbs_d3==0); % includes the skipinterp positions; a zero weight against an infinite node gives 0*(-Inf)=NaN
                EV(aprimeProbs_d3==1)=EV1(aprimeProbs_d3==1);
            else
                % l_a2==2: nested 2-corner interp over the four a2 corners, with skipinterp at each level
                % and per-contribution NaN cleanup so a zero weight against an infinite node (0*(-Inf)=NaN)
                % does not poison the sum.
                V_ll=reshape(EV(aprime_ll,:),[N_d2,N_a2,N_u,N_bothz]);
                V_hl=reshape(EV(aprime_hl,:),[N_d2,N_a2,N_u,N_bothz]);
                V_lh=reshape(EV(aprime_lh,:),[N_d2,N_a2,N_u,N_bothz]);
                V_hh=reshape(EV(aprime_hh,:),[N_d2,N_a2,N_u,N_bothz]);
                % inner level: interpolate over the a2_1 dimension, at each a2_2 corner
                p1_lo=prob_1; p1_lo(V_ll==V_hl)=0;
                c_ll=p1_lo.*V_ll; c_ll(isnan(c_ll))=0;
                c_hl=(1-p1_lo).*V_hl; c_hl(isnan(c_hl))=0;
                EV_lo=c_ll+c_hl;
                p1_hi=prob_1; p1_hi(V_lh==V_hh)=0;
                c_lh=p1_hi.*V_lh; c_lh(isnan(c_lh))=0;
                c_hh=(1-p1_hi).*V_hh; c_hh(isnan(c_hh))=0;
                EV_hi=c_lh+c_hh;
                % outer level: interpolate those two over the a2_2 dimension
                p2=prob_2; p2(EV_lo==EV_hi)=0;
                c_lo=p2.*EV_lo; c_lo(isnan(c_lo))=0;
                c_hi=(1-p2).*EV_hi; c_hi(isnan(c_hi))=0;
                EV=c_lo+c_hi;
            end
            EV=EV.*pi_u; EV(isnan(EV))=0; % a zero pi_u against an infinite node gives 0*(-Inf)=NaN, so zero the term BEFORE summing
            EV=squeeze(sum(EV,3)); % (d2,a2,bothz)

            DiscountedEV=DiscountFactorParamsVec*repelem(EV,N_d1,1,1);

            for e_c=1:N_e
                e_val=e_gridvals_J(e_c,:,N_j);
                ReturnMatrix_d3e=CreateReturnFnMatrix_Case2_Disc_e(ReturnFn, [n_d1,n_d2,1], n_a2, n_bothz, special_n_e, d123_gridvals_val, a2_gridvals, bothz_gridvals_J(:,:,N_j), e_val, ReturnFnParamsCell);

                entireRHS_e=ReturnMatrix_d3e+DiscountedEV;

                [Vtemp,maxindex]=max(entireRHS_e,[],1);
                V_ford3_jj(:,:,e_c,d3_c)=shiftdim(Vtemp,1);
                Policy_ford3_jj(:,:,e_c,d3_c)=shiftdim(maxindex,1);
            end
        end
    elseif vfoptions.lowmemory==2
        for d3_c=1:N_d3
            d123_gridvals_val=[d12_gridvals,repelem(d3_grid(d3_c),N_d12,1)];
            pi_bothz=kron(pi_z_J(:,:,N_j),pi_semiz_J(:,:,d3_c,N_j));

            EVinf=(EVpre==-Inf);
            EV=EVpre;
            EV(EVinf)=-1e250; % stop -Inf*0 -> NaN inside the product
            EV=EV*pi_bothz';
            EV(EVinf*(pi_bothz'>0)>0)=-Inf; % exact -Inf restoration
            EV=reshape(EV,[N_a,1,N_bothz]);

            if length(n_a2)==1
                EV1=reshape(EV(aprimeIndex,:),[N_d2,N_a2,N_u,N_bothz]);
                EV2=reshape(EV(aprimeplus1Index,:),[N_d2,N_a2,N_u,N_bothz]);

                skipinterp=(EV1==EV2);
                aprimeProbs_d3=aprimeProbs; % fresh per d3: skipinterp varies with d3_c, so the zeroing must not accumulate
                aprimeProbs_d3(skipinterp)=0;

                EV=EV1.*aprimeProbs_d3+EV2.*(1-aprimeProbs_d3);
                EV(aprimeProbs_d3==0)=EV2(aprimeProbs_d3==0); % includes the skipinterp positions; a zero weight against an infinite node gives 0*(-Inf)=NaN
                EV(aprimeProbs_d3==1)=EV1(aprimeProbs_d3==1);
            else
                % l_a2==2: nested 2-corner interp over the four a2 corners, with skipinterp at each level
                % and per-contribution NaN cleanup so a zero weight against an infinite node (0*(-Inf)=NaN)
                % does not poison the sum.
                V_ll=reshape(EV(aprime_ll,:),[N_d2,N_a2,N_u,N_bothz]);
                V_hl=reshape(EV(aprime_hl,:),[N_d2,N_a2,N_u,N_bothz]);
                V_lh=reshape(EV(aprime_lh,:),[N_d2,N_a2,N_u,N_bothz]);
                V_hh=reshape(EV(aprime_hh,:),[N_d2,N_a2,N_u,N_bothz]);
                % inner level: interpolate over the a2_1 dimension, at each a2_2 corner
                p1_lo=prob_1; p1_lo(V_ll==V_hl)=0;
                c_ll=p1_lo.*V_ll; c_ll(isnan(c_ll))=0;
                c_hl=(1-p1_lo).*V_hl; c_hl(isnan(c_hl))=0;
                EV_lo=c_ll+c_hl;
                p1_hi=prob_1; p1_hi(V_lh==V_hh)=0;
                c_lh=p1_hi.*V_lh; c_lh(isnan(c_lh))=0;
                c_hh=(1-p1_hi).*V_hh; c_hh(isnan(c_hh))=0;
                EV_hi=c_lh+c_hh;
                % outer level: interpolate those two over the a2_2 dimension
                p2=prob_2; p2(EV_lo==EV_hi)=0;
                c_lo=p2.*EV_lo; c_lo(isnan(c_lo))=0;
                c_hi=(1-p2).*EV_hi; c_hi(isnan(c_hi))=0;
                EV=c_lo+c_hi;
            end
            EV=EV.*pi_u; EV(isnan(EV))=0; % a zero pi_u against an infinite node gives 0*(-Inf)=NaN, so zero the term BEFORE summing
            EV=squeeze(sum(EV,3)); % (d2,a2,bothz)

            DiscountedEV=DiscountFactorParamsVec*repelem(EV,N_d1,1,1);

            for z_c=1:N_z
                semizblock=(z_c-1)*N_semiz+(1:N_semiz);
                z_val=bothz_gridvals_J(semizblock,:,N_j);
                DiscountedEV_z=DiscountedEV(:,:,semizblock);
                for e_c=1:N_e
                    e_val=e_gridvals_J(e_c,:,N_j);
                    ReturnMatrix_d3ze=CreateReturnFnMatrix_Case2_Disc_e(ReturnFn, [n_d1,n_d2,1], n_a2, special_n_semiz, special_n_e, d123_gridvals_val, a2_gridvals, z_val, e_val, ReturnFnParamsCell);

                    entireRHS_ze=ReturnMatrix_d3ze+DiscountedEV_z;

                    [Vtemp,maxindex]=max(entireRHS_ze,[],1);
                    V_ford3_jj(:,semizblock,e_c,d3_c)=shiftdim(Vtemp,1);
                    Policy_ford3_jj(:,semizblock,e_c,d3_c)=shiftdim(maxindex,1);
                end
            end
        end
    elseif vfoptions.lowmemory==3
        for d3_c=1:N_d3
            d123_gridvals_val=[d12_gridvals,repelem(d3_grid(d3_c),N_d12,1)];
            pi_bothz=kron(pi_z_J(:,:,N_j),pi_semiz_J(:,:,d3_c,N_j));

            EVinf=(EVpre==-Inf);
            EV=EVpre;
            EV(EVinf)=-1e250; % stop -Inf*0 -> NaN inside the product
            EV=EV*pi_bothz';
            EV(EVinf*(pi_bothz'>0)>0)=-Inf; % exact -Inf restoration
            EV=reshape(EV,[N_a,1,N_bothz]);

            if length(n_a2)==1
                EV1=reshape(EV(aprimeIndex,:),[N_d2,N_a2,N_u,N_bothz]);
                EV2=reshape(EV(aprimeplus1Index,:),[N_d2,N_a2,N_u,N_bothz]);

                skipinterp=(EV1==EV2);
                aprimeProbs_d3=aprimeProbs; % fresh per d3: skipinterp varies with d3_c, so the zeroing must not accumulate
                aprimeProbs_d3(skipinterp)=0;

                EV=EV1.*aprimeProbs_d3+EV2.*(1-aprimeProbs_d3);
                EV(aprimeProbs_d3==0)=EV2(aprimeProbs_d3==0); % includes the skipinterp positions; a zero weight against an infinite node gives 0*(-Inf)=NaN
                EV(aprimeProbs_d3==1)=EV1(aprimeProbs_d3==1);
            else
                % l_a2==2: nested 2-corner interp over the four a2 corners, with skipinterp at each level
                % and per-contribution NaN cleanup so a zero weight against an infinite node (0*(-Inf)=NaN)
                % does not poison the sum.
                V_ll=reshape(EV(aprime_ll,:),[N_d2,N_a2,N_u,N_bothz]);
                V_hl=reshape(EV(aprime_hl,:),[N_d2,N_a2,N_u,N_bothz]);
                V_lh=reshape(EV(aprime_lh,:),[N_d2,N_a2,N_u,N_bothz]);
                V_hh=reshape(EV(aprime_hh,:),[N_d2,N_a2,N_u,N_bothz]);
                % inner level: interpolate over the a2_1 dimension, at each a2_2 corner
                p1_lo=prob_1; p1_lo(V_ll==V_hl)=0;
                c_ll=p1_lo.*V_ll; c_ll(isnan(c_ll))=0;
                c_hl=(1-p1_lo).*V_hl; c_hl(isnan(c_hl))=0;
                EV_lo=c_ll+c_hl;
                p1_hi=prob_1; p1_hi(V_lh==V_hh)=0;
                c_lh=p1_hi.*V_lh; c_lh(isnan(c_lh))=0;
                c_hh=(1-p1_hi).*V_hh; c_hh(isnan(c_hh))=0;
                EV_hi=c_lh+c_hh;
                % outer level: interpolate those two over the a2_2 dimension
                p2=prob_2; p2(EV_lo==EV_hi)=0;
                c_lo=p2.*EV_lo; c_lo(isnan(c_lo))=0;
                c_hi=(1-p2).*EV_hi; c_hi(isnan(c_hi))=0;
                EV=c_lo+c_hi;
            end
            EV=EV.*pi_u; EV(isnan(EV))=0; % a zero pi_u against an infinite node gives 0*(-Inf)=NaN, so zero the term BEFORE summing
            EV=squeeze(sum(EV,3)); % (d2,a2,bothz)

            DiscountedEV=DiscountFactorParamsVec*repelem(EV,N_d1,1,1);

            for z_c=1:N_bothz
                z_val=bothz_gridvals_J(z_c,:,N_j);
                DiscountedEV_z=DiscountedEV(:,:,z_c);

                for e_c=1:N_e
                    e_val=e_gridvals_J(e_c,:,N_j);

                    ReturnMatrix_d3ze=CreateReturnFnMatrix_Case2_Disc_e(ReturnFn, [n_d1,n_d2,1], n_a2, special_n_bothz, special_n_e, d123_gridvals_val, a2_gridvals, z_val, e_val, ReturnFnParamsCell);

                    entireRHS_ze=ReturnMatrix_d3ze+DiscountedEV_z;

                    [Vtemp,maxindex]=max(entireRHS_ze,[],1);
                    V_ford3_jj(:,z_c,e_c,d3_c)=Vtemp;
                    Policy_ford3_jj(:,z_c,e_c,d3_c)=maxindex;
                end
            end
        end
    end

    [V_jj,maxindex]=max(V_ford3_jj,[],4);
    V(:,:,:,N_j)=V_jj;
    Policy3(3,:,:,:,N_j)=shiftdim(maxindex,-1); % d3
    maxindex=reshape(maxindex,[N_a*N_bothz*N_e,1]);
    d12_ind=reshape(Policy_ford3_jj((1:1:N_a*N_bothz*N_e)'+(N_a*N_bothz*N_e)*(maxindex-1)),[1,N_a,N_bothz,N_e]);
    Policy3(1,:,:,:,N_j)=rem(d12_ind-1,N_d1)+1; % d1
    Policy3(2,:,:,:,N_j)=ceil(d12_ind/N_d1);    % d2
end


%% Iterate backwards through j.
for reverse_j=1:N_j-1
    jj=N_j-reverse_j;

    if vfoptions.verbose==1
        fprintf('Finite horizon: %i of %i \n',jj, N_j)
    end

    ReturnFnParamsCell=CreateCellFromParams(Parameters, ReturnFnParamNames,jj);
    DiscountFactorParamsVec=CreateVectorFromParams(Parameters, DiscountFactorParamNames,jj);
    DiscountFactorParamsVec=prod(DiscountFactorParamsVec);

    aprimeFnParamsVec=CreateVectorFromParams(Parameters, aprimeFnParamNames,jj);
    [a2primeIndex,a2primeProbs]=CreateExperienceAssetuFnMatrix(aprimeFn, n_d2, n_a2, n_u, d2_gridvals, a2_grid, u_gridvals, aprimeFnParamsVec,2);
    if length(n_a2)==2
        % l_a2==2: the builder returns PER-DIM FACTORED output with the a2-dim index leading.
        % Pull out the two lower indexes and their probs, each shaped exactly as the l_a2==1
        % a2primeIndex/a2primeProbs would be, then Kron-fold the four corners of the a2 lattice.
        % a2k_ll/_hl/_lh/_hh are drop-in replacements for (a2primeIndex) and (a2primeIndex+1),
        % and pr_1/pr_2 for a2primeProbs, so every site below reads the same as the l_a2==1 one.
        n_a2_1=n_a2(1);
        loIdx_1=reshape(a2primeIndex(1,:),[N_d2,N_a2,N_u]);
        loIdx_2=reshape(a2primeIndex(2,:),[N_d2,N_a2,N_u]);
        pr_1=reshape(a2primeProbs(1,:),[N_d2,N_a2,N_u]);
        pr_2=reshape(a2primeProbs(2,:),[N_d2,N_a2,N_u]);
        a2k_ll=loIdx_1+n_a2_1*(loIdx_2-1);
        a2k_hl=(loIdx_1+1)+n_a2_1*(loIdx_2-1);
        a2k_lh=loIdx_1+n_a2_1*loIdx_2;
        a2k_hh=(loIdx_1+1)+n_a2_1*loIdx_2;
        prob_1=pr_1;
        prob_2=pr_2;
    end
    if length(n_a2)==1
        aprimeIndex=a2primeIndex;
        aprimeplus1Index=a2primeIndex+1;
        aprimeProbs=repmat(a2primeProbs,1,1,1,N_bothz);
    else
        aprime_ll=a2k_ll;
        aprime_hl=a2k_hl;
        aprime_lh=a2k_lh;
        aprime_hh=a2k_hh;
        prob_1=repmat(pr_1,1,1,1,N_bothz);
        prob_2=repmat(pr_2,1,1,1,N_bothz);
    end

    EVpre=sum(V(:,:,:,jj+1).*shiftdim(pi_e_J(:,jj+1),-2),3);

    if vfoptions.lowmemory==0
        for d3_c=1:N_d3
            d123_gridvals_val=[d12_gridvals,repelem(d3_grid(d3_c),N_d12,1)];
            pi_bothz=kron(pi_z_J(:,:,jj),pi_semiz_J(:,:,d3_c,jj));

            ReturnMatrix_d3=CreateReturnFnMatrix_Case2_Disc_e(ReturnFn, [n_d1,n_d2,1], n_a2, n_bothz, n_e, d123_gridvals_val, a2_gridvals, bothz_gridvals_J(:,:,jj), e_gridvals_J(:,:,jj), ReturnFnParamsCell);

            EVinf=(EVpre==-Inf);
            EV=EVpre;
            EV(EVinf)=-1e250; % stop -Inf*0 -> NaN inside the product
            EV=EV*pi_bothz';
            EV(EVinf*(pi_bothz'>0)>0)=-Inf; % exact -Inf restoration
            EV=reshape(EV,[N_a,1,N_bothz]);

            if length(n_a2)==1
                EV1=reshape(EV(aprimeIndex,:),[N_d2,N_a2,N_u,N_bothz]);
                EV2=reshape(EV(aprimeplus1Index,:),[N_d2,N_a2,N_u,N_bothz]);

                skipinterp=(EV1==EV2);
                aprimeProbs_d3=aprimeProbs; % fresh per d3: skipinterp varies with d3_c, so the zeroing must not accumulate
                aprimeProbs_d3(skipinterp)=0;

                EV=EV1.*aprimeProbs_d3+EV2.*(1-aprimeProbs_d3);
                EV(aprimeProbs_d3==0)=EV2(aprimeProbs_d3==0); % includes the skipinterp positions; a zero weight against an infinite node gives 0*(-Inf)=NaN
                EV(aprimeProbs_d3==1)=EV1(aprimeProbs_d3==1);
            else
                % l_a2==2: nested 2-corner interp over the four a2 corners, with skipinterp at each level
                % and per-contribution NaN cleanup so a zero weight against an infinite node (0*(-Inf)=NaN)
                % does not poison the sum.
                V_ll=reshape(EV(aprime_ll,:),[N_d2,N_a2,N_u,N_bothz]);
                V_hl=reshape(EV(aprime_hl,:),[N_d2,N_a2,N_u,N_bothz]);
                V_lh=reshape(EV(aprime_lh,:),[N_d2,N_a2,N_u,N_bothz]);
                V_hh=reshape(EV(aprime_hh,:),[N_d2,N_a2,N_u,N_bothz]);
                % inner level: interpolate over the a2_1 dimension, at each a2_2 corner
                p1_lo=prob_1; p1_lo(V_ll==V_hl)=0;
                c_ll=p1_lo.*V_ll; c_ll(isnan(c_ll))=0;
                c_hl=(1-p1_lo).*V_hl; c_hl(isnan(c_hl))=0;
                EV_lo=c_ll+c_hl;
                p1_hi=prob_1; p1_hi(V_lh==V_hh)=0;
                c_lh=p1_hi.*V_lh; c_lh(isnan(c_lh))=0;
                c_hh=(1-p1_hi).*V_hh; c_hh(isnan(c_hh))=0;
                EV_hi=c_lh+c_hh;
                % outer level: interpolate those two over the a2_2 dimension
                p2=prob_2; p2(EV_lo==EV_hi)=0;
                c_lo=p2.*EV_lo; c_lo(isnan(c_lo))=0;
                c_hi=(1-p2).*EV_hi; c_hi(isnan(c_hi))=0;
                EV=c_lo+c_hi;
            end
            EV=EV.*pi_u; EV(isnan(EV))=0; % a zero pi_u against an infinite node gives 0*(-Inf)=NaN, so zero the term BEFORE summing
            EV=squeeze(sum(EV,3)); % (d2,a2,bothz)

            entireRHS=ReturnMatrix_d3+DiscountFactorParamsVec*repelem(EV,N_d1,1,1);

            [Vtemp,maxindex]=max(entireRHS,[],1);
            V_ford3_jj(:,:,:,d3_c)=shiftdim(Vtemp,1);
            Policy_ford3_jj(:,:,:,d3_c)=shiftdim(maxindex,1);
        end
    elseif vfoptions.lowmemory==1
        for d3_c=1:N_d3
            d123_gridvals_val=[d12_gridvals,repelem(d3_grid(d3_c),N_d12,1)];
            pi_bothz=kron(pi_z_J(:,:,jj),pi_semiz_J(:,:,d3_c,jj));

            EVinf=(EVpre==-Inf);
            EV=EVpre;
            EV(EVinf)=-1e250; % stop -Inf*0 -> NaN inside the product
            EV=EV*pi_bothz';
            EV(EVinf*(pi_bothz'>0)>0)=-Inf; % exact -Inf restoration
            EV=reshape(EV,[N_a,1,N_bothz]);

            if length(n_a2)==1
                EV1=reshape(EV(aprimeIndex,:),[N_d2,N_a2,N_u,N_bothz]);
                EV2=reshape(EV(aprimeplus1Index,:),[N_d2,N_a2,N_u,N_bothz]);

                skipinterp=(EV1==EV2);
                aprimeProbs_d3=aprimeProbs; % fresh per d3: skipinterp varies with d3_c, so the zeroing must not accumulate
                aprimeProbs_d3(skipinterp)=0;

                EV=EV1.*aprimeProbs_d3+EV2.*(1-aprimeProbs_d3);
                EV(aprimeProbs_d3==0)=EV2(aprimeProbs_d3==0); % includes the skipinterp positions; a zero weight against an infinite node gives 0*(-Inf)=NaN
                EV(aprimeProbs_d3==1)=EV1(aprimeProbs_d3==1);
            else
                % l_a2==2: nested 2-corner interp over the four a2 corners, with skipinterp at each level
                % and per-contribution NaN cleanup so a zero weight against an infinite node (0*(-Inf)=NaN)
                % does not poison the sum.
                V_ll=reshape(EV(aprime_ll,:),[N_d2,N_a2,N_u,N_bothz]);
                V_hl=reshape(EV(aprime_hl,:),[N_d2,N_a2,N_u,N_bothz]);
                V_lh=reshape(EV(aprime_lh,:),[N_d2,N_a2,N_u,N_bothz]);
                V_hh=reshape(EV(aprime_hh,:),[N_d2,N_a2,N_u,N_bothz]);
                % inner level: interpolate over the a2_1 dimension, at each a2_2 corner
                p1_lo=prob_1; p1_lo(V_ll==V_hl)=0;
                c_ll=p1_lo.*V_ll; c_ll(isnan(c_ll))=0;
                c_hl=(1-p1_lo).*V_hl; c_hl(isnan(c_hl))=0;
                EV_lo=c_ll+c_hl;
                p1_hi=prob_1; p1_hi(V_lh==V_hh)=0;
                c_lh=p1_hi.*V_lh; c_lh(isnan(c_lh))=0;
                c_hh=(1-p1_hi).*V_hh; c_hh(isnan(c_hh))=0;
                EV_hi=c_lh+c_hh;
                % outer level: interpolate those two over the a2_2 dimension
                p2=prob_2; p2(EV_lo==EV_hi)=0;
                c_lo=p2.*EV_lo; c_lo(isnan(c_lo))=0;
                c_hi=(1-p2).*EV_hi; c_hi(isnan(c_hi))=0;
                EV=c_lo+c_hi;
            end
            EV=EV.*pi_u; EV(isnan(EV))=0; % a zero pi_u against an infinite node gives 0*(-Inf)=NaN, so zero the term BEFORE summing
            EV=squeeze(sum(EV,3)); % (d2,a2,bothz)

            DiscountedEV=DiscountFactorParamsVec*repelem(EV,N_d1,1,1);

            for e_c=1:N_e
                e_val=e_gridvals_J(e_c,:,jj);
                ReturnMatrix_d3e=CreateReturnFnMatrix_Case2_Disc_e(ReturnFn, [n_d1,n_d2,1], n_a2, n_bothz, special_n_e, d123_gridvals_val, a2_gridvals, bothz_gridvals_J(:,:,jj), e_val, ReturnFnParamsCell);

                entireRHS_e=ReturnMatrix_d3e+DiscountedEV;

                [Vtemp,maxindex]=max(entireRHS_e,[],1);
                V_ford3_jj(:,:,e_c,d3_c)=shiftdim(Vtemp,1);
                Policy_ford3_jj(:,:,e_c,d3_c)=shiftdim(maxindex,1);
            end
        end
    elseif vfoptions.lowmemory==2
        for d3_c=1:N_d3
            d123_gridvals_val=[d12_gridvals,repelem(d3_grid(d3_c),N_d12,1)];
            pi_bothz=kron(pi_z_J(:,:,jj),pi_semiz_J(:,:,d3_c,jj));

            EVinf=(EVpre==-Inf);
            EV=EVpre;
            EV(EVinf)=-1e250; % stop -Inf*0 -> NaN inside the product
            EV=EV*pi_bothz';
            EV(EVinf*(pi_bothz'>0)>0)=-Inf; % exact -Inf restoration
            EV=reshape(EV,[N_a,1,N_bothz]);

            if length(n_a2)==1
                EV1=reshape(EV(aprimeIndex,:),[N_d2,N_a2,N_u,N_bothz]);
                EV2=reshape(EV(aprimeplus1Index,:),[N_d2,N_a2,N_u,N_bothz]);

                skipinterp=(EV1==EV2);
                aprimeProbs_d3=aprimeProbs; % fresh per d3: skipinterp varies with d3_c, so the zeroing must not accumulate
                aprimeProbs_d3(skipinterp)=0;

                EV=EV1.*aprimeProbs_d3+EV2.*(1-aprimeProbs_d3);
                EV(aprimeProbs_d3==0)=EV2(aprimeProbs_d3==0); % includes the skipinterp positions; a zero weight against an infinite node gives 0*(-Inf)=NaN
                EV(aprimeProbs_d3==1)=EV1(aprimeProbs_d3==1);
            else
                % l_a2==2: nested 2-corner interp over the four a2 corners, with skipinterp at each level
                % and per-contribution NaN cleanup so a zero weight against an infinite node (0*(-Inf)=NaN)
                % does not poison the sum.
                V_ll=reshape(EV(aprime_ll,:),[N_d2,N_a2,N_u,N_bothz]);
                V_hl=reshape(EV(aprime_hl,:),[N_d2,N_a2,N_u,N_bothz]);
                V_lh=reshape(EV(aprime_lh,:),[N_d2,N_a2,N_u,N_bothz]);
                V_hh=reshape(EV(aprime_hh,:),[N_d2,N_a2,N_u,N_bothz]);
                % inner level: interpolate over the a2_1 dimension, at each a2_2 corner
                p1_lo=prob_1; p1_lo(V_ll==V_hl)=0;
                c_ll=p1_lo.*V_ll; c_ll(isnan(c_ll))=0;
                c_hl=(1-p1_lo).*V_hl; c_hl(isnan(c_hl))=0;
                EV_lo=c_ll+c_hl;
                p1_hi=prob_1; p1_hi(V_lh==V_hh)=0;
                c_lh=p1_hi.*V_lh; c_lh(isnan(c_lh))=0;
                c_hh=(1-p1_hi).*V_hh; c_hh(isnan(c_hh))=0;
                EV_hi=c_lh+c_hh;
                % outer level: interpolate those two over the a2_2 dimension
                p2=prob_2; p2(EV_lo==EV_hi)=0;
                c_lo=p2.*EV_lo; c_lo(isnan(c_lo))=0;
                c_hi=(1-p2).*EV_hi; c_hi(isnan(c_hi))=0;
                EV=c_lo+c_hi;
            end
            EV=EV.*pi_u; EV(isnan(EV))=0; % a zero pi_u against an infinite node gives 0*(-Inf)=NaN, so zero the term BEFORE summing
            EV=squeeze(sum(EV,3)); % (d2,a2,bothz)

            DiscountedEV=DiscountFactorParamsVec*repelem(EV,N_d1,1,1);

            for z_c=1:N_z
                semizblock=(z_c-1)*N_semiz+(1:N_semiz);
                z_val=bothz_gridvals_J(semizblock,:,jj);
                DiscountedEV_z=DiscountedEV(:,:,semizblock);
                for e_c=1:N_e
                    e_val=e_gridvals_J(e_c,:,jj);
                    ReturnMatrix_d3ze=CreateReturnFnMatrix_Case2_Disc_e(ReturnFn, [n_d1,n_d2,1], n_a2, special_n_semiz, special_n_e, d123_gridvals_val, a2_gridvals, z_val, e_val, ReturnFnParamsCell);

                    entireRHS_ze=ReturnMatrix_d3ze+DiscountedEV_z;

                    [Vtemp,maxindex]=max(entireRHS_ze,[],1);
                    V_ford3_jj(:,semizblock,e_c,d3_c)=shiftdim(Vtemp,1);
                    Policy_ford3_jj(:,semizblock,e_c,d3_c)=shiftdim(maxindex,1);
                end
            end
        end
    elseif vfoptions.lowmemory==3
        for d3_c=1:N_d3
            d123_gridvals_val=[d12_gridvals,repelem(d3_grid(d3_c),N_d12,1)];
            pi_bothz=kron(pi_z_J(:,:,jj),pi_semiz_J(:,:,d3_c,jj));

            EVinf=(EVpre==-Inf);
            EV=EVpre;
            EV(EVinf)=-1e250; % stop -Inf*0 -> NaN inside the product
            EV=EV*pi_bothz';
            EV(EVinf*(pi_bothz'>0)>0)=-Inf; % exact -Inf restoration
            EV=reshape(EV,[N_a,1,N_bothz]);

            if length(n_a2)==1
                EV1=reshape(EV(aprimeIndex,:),[N_d2,N_a2,N_u,N_bothz]);
                EV2=reshape(EV(aprimeplus1Index,:),[N_d2,N_a2,N_u,N_bothz]);

                skipinterp=(EV1==EV2);
                aprimeProbs_d3=aprimeProbs; % fresh per d3: skipinterp varies with d3_c, so the zeroing must not accumulate
                aprimeProbs_d3(skipinterp)=0;

                EV=EV1.*aprimeProbs_d3+EV2.*(1-aprimeProbs_d3);
                EV(aprimeProbs_d3==0)=EV2(aprimeProbs_d3==0); % includes the skipinterp positions; a zero weight against an infinite node gives 0*(-Inf)=NaN
                EV(aprimeProbs_d3==1)=EV1(aprimeProbs_d3==1);
            else
                % l_a2==2: nested 2-corner interp over the four a2 corners, with skipinterp at each level
                % and per-contribution NaN cleanup so a zero weight against an infinite node (0*(-Inf)=NaN)
                % does not poison the sum.
                V_ll=reshape(EV(aprime_ll,:),[N_d2,N_a2,N_u,N_bothz]);
                V_hl=reshape(EV(aprime_hl,:),[N_d2,N_a2,N_u,N_bothz]);
                V_lh=reshape(EV(aprime_lh,:),[N_d2,N_a2,N_u,N_bothz]);
                V_hh=reshape(EV(aprime_hh,:),[N_d2,N_a2,N_u,N_bothz]);
                % inner level: interpolate over the a2_1 dimension, at each a2_2 corner
                p1_lo=prob_1; p1_lo(V_ll==V_hl)=0;
                c_ll=p1_lo.*V_ll; c_ll(isnan(c_ll))=0;
                c_hl=(1-p1_lo).*V_hl; c_hl(isnan(c_hl))=0;
                EV_lo=c_ll+c_hl;
                p1_hi=prob_1; p1_hi(V_lh==V_hh)=0;
                c_lh=p1_hi.*V_lh; c_lh(isnan(c_lh))=0;
                c_hh=(1-p1_hi).*V_hh; c_hh(isnan(c_hh))=0;
                EV_hi=c_lh+c_hh;
                % outer level: interpolate those two over the a2_2 dimension
                p2=prob_2; p2(EV_lo==EV_hi)=0;
                c_lo=p2.*EV_lo; c_lo(isnan(c_lo))=0;
                c_hi=(1-p2).*EV_hi; c_hi(isnan(c_hi))=0;
                EV=c_lo+c_hi;
            end
            EV=EV.*pi_u; EV(isnan(EV))=0; % a zero pi_u against an infinite node gives 0*(-Inf)=NaN, so zero the term BEFORE summing
            EV=squeeze(sum(EV,3)); % (d2,a2,bothz)

            DiscountedEV=DiscountFactorParamsVec*repelem(EV,N_d1,1,1);

            for z_c=1:N_bothz
                z_val=bothz_gridvals_J(z_c,:,jj);
                DiscountedEV_z=DiscountedEV(:,:,z_c);

                for e_c=1:N_e
                    e_val=e_gridvals_J(e_c,:,jj);

                    ReturnMatrix_d3ze=CreateReturnFnMatrix_Case2_Disc_e(ReturnFn, [n_d1,n_d2,1], n_a2, special_n_bothz, special_n_e, d123_gridvals_val, a2_gridvals, z_val, e_val, ReturnFnParamsCell);

                    entireRHS_ze=ReturnMatrix_d3ze+DiscountedEV_z;

                    [Vtemp,maxindex]=max(entireRHS_ze,[],1);
                    V_ford3_jj(:,z_c,e_c,d3_c)=Vtemp;
                    Policy_ford3_jj(:,z_c,e_c,d3_c)=maxindex;
                end
            end
        end
    end

    [V_jj,maxindex]=max(V_ford3_jj,[],4);
    V(:,:,:,jj)=V_jj;
    Policy3(3,:,:,:,jj)=shiftdim(maxindex,-1); % d3
    maxindex=reshape(maxindex,[N_a*N_bothz*N_e,1]);
    d12_ind=reshape(Policy_ford3_jj((1:1:N_a*N_bothz*N_e)'+(N_a*N_bothz*N_e)*(maxindex-1)),[1,N_a,N_bothz,N_e]);
    Policy3(1,:,:,:,jj)=rem(d12_ind-1,N_d1)+1; % d1
    Policy3(2,:,:,:,jj)=ceil(d12_ind/N_d1);    % d2
end


end
