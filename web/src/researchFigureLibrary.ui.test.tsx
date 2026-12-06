// @vitest-environment jsdom
import {afterEach,expect,it,vi} from 'vitest';
import {cleanup,fireEvent,render,screen,waitFor} from '@testing-library/react';
import ResearchFigureLibrary from './ResearchFigureLibrary';
const mocks=vi.hoisted(()=>({searchScientificFigures:vi.fn(),renderScientificSupplement:vi.fn()}));
vi.mock('./api',()=>mocks);
afterEach(()=>{cleanup();vi.clearAllMocks();});
const row={kind:'spatial_elevation_discontinuity_edges',title:'Native discontinuity edge network',source_tool:'terrain_morphology',family:'spatial_publication',category:'thematic_map',eligible_in_professional_selection:true,default_in_professional_report:false,relevance:1};
it('exposes a non-core figure from the full searchable professional catalog',async()=>{
 const request=vi.fn();mocks.searchScientificFigures.mockResolvedValue({registered:968,eligible:968,matched:1,offset:0,items:[row]});
 render(<ResearchFigureLibrary projectId="project" token="token" onRequest={request}/>);
 fireEvent.click(screen.getByRole('button',{name:'Open complete figure library'}));
 await screen.findByText('968 / 968 eligible for professional selection · 1 matching figures');
 fireEvent.change(screen.getByLabelText('Find a scientific figure'),{target:{value:'discontinuity'}});
 fireEvent.click(screen.getByRole('button',{name:'Search figures'}));
 await waitFor(()=>expect(mocks.searchScientificFigures).toHaveBeenCalledWith('project','token','discontinuity','','',0,40));
 fireEvent.click(await screen.findByRole('button',{name:'Native discontinuity edge network · terrain_morphology'}));
 fireEvent.click(screen.getByRole('button',{name:'Request this figure in research plan'}));
 expect(request).toHaveBeenCalledWith(row);
});
it('generates a non-core figure from a compatible completed source step',async()=>{
 mocks.searchScientificFigures.mockResolvedValue({registered:968,eligible:968,matched:1,offset:0,items:[row]});
 mocks.renderScientificSupplement.mockResolvedValue({blob:new Blob(['png'],{type:'image/png'}),sourceHash:'a'.repeat(64)});
 vi.stubGlobal('URL',{createObjectURL:vi.fn(()=> 'blob:figure'),revokeObjectURL:vi.fn()});
 try{
   render(<ResearchFigureLibrary projectId="project" token="token" runId="run" steps={[{id:'morph',tool:'terrain_morphology'}]}/>);
   fireEvent.click(screen.getByRole('button',{name:'Open complete figure library'}));
   fireEvent.click(await screen.findByRole('button',{name:'Native discontinuity edge network · terrain_morphology'}));
   fireEvent.click(screen.getByRole('button',{name:'Generate scientific figure'}));
   await screen.findByAltText(row.title);
   expect(mocks.renderScientificSupplement).toHaveBeenCalledWith('project','token','run','morph',row.kind,'png');
   await waitFor(()=>expect((screen.getByRole('button',{name:'Preview transparent figure'}) as HTMLButtonElement).disabled).toBe(false));
   fireEvent.click(screen.getByRole('button',{name:'Preview transparent figure'}));
   await waitFor(()=>expect(mocks.renderScientificSupplement).toHaveBeenCalledWith('project','token','run','morph',row.kind,'transparent_png'));
   expect(screen.getByRole('button',{name:'Download transparent SVG'})).toBeTruthy();
 }finally{cleanup();vi.unstubAllGlobals();}
});
